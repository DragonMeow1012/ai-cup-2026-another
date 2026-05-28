# 2026 AI CUP — 桌球比賽逐拍預測

當前 `main` 狀態：**exp02 (Transformer + end-marker fix + actionId 15-18 mask + LB-honest threshold tuning)**

LB-honest val 分數（drop_end_marker=True + last-position-only F1, seed=42）：
- F1_action = **0.5025**, F1_point = **0.2057**, AUC = **0.9948**
- **Final = 0.4823**（baseline LSTM 在同一份乾淨 val 上的 Final 預估 ~0.30）

本檔僅描述「最新 Ours 相對於 baseline 的修改」。所有歷史在 `git log --all --graph --oneline`。

---

## 任務概述

對每一個 `rally_uid`（一回合），輸入該回合所有歷史拍 (`strikeNumber=1..n-1`) 的脈絡特徵，預測第 n 拍（=「下一拍」）：

| 欄位 | 意義 | 任務型態 | 評分 |
|---|---|---|---|
| `actionId` | 球種類別（19 類） | 序列下一步多分類 | macro-F1 × 0.4 |
| `pointId`  | 落點區域（10 類）   | 序列下一步多分類 | macro-F1 × 0.4 |
| `serverGetPoint` | 該回合是否由發球方得分 | rally-level 二分類 | AUC × 0.2 |

資料：`dataset/train.csv`（14,995 rallies, 84,707 strokes）、`dataset/test_new.csv`（1,845 rallies, 5,668 strokes, **無 actionId/pointId label**）。

---

## EDA 揭露的兩個關鍵 bug（baseline 與 exp01 都中招）

1. **End-marker 假行污染**：train 每 rally 末位是「結束標記」行，pointId=0 99.99%、actionId=0 13.6%、其他欄位部分填入「對手如果要打應該會怎麼打」。Baseline LSTM 與 exp01 都拿這假行當「下一拍 label」訓練，約 **18% 訓練 labels 是垃圾**。Test 沒有這假行 → 訓練分布 ≠ 推論分布。
2. **actionId 15-18 不會出現在 next-stroke**：發球種類只在 `strikeNumber=1`，「下一拍」永遠不是發球；強制讓 softmax 把這 4 個機率學成 0 可省 22% 容量。

---

## Ours (current `main` = exp02)

### 核心架構：StrokeTransformer + per-feature tokenization + drop_end_marker + actionId 15-18 mask

```
特徵欄位:
  per-stroke categorical = [sex, handId, strengthId, spinId, pointId,
                            actionId, positionId, strikeId, scoreSelf,
                            scoreOther, strikeNumber]            # 11
  player                  = [gamePlayerId, gamePlayerOtherId]    # 2

# 訓練資料 (含 EDA-1 fix)
for each rally g in train:
    g = g.sort_values(strikeNumber)
    g = g.iloc[:-1]                  # 丟掉結束標記假行    ← EDA-1 fix
    input[t] = g[t]                  ; t = 0..T_eff-2
    label_a[t] = g[t+1].actionId
    label_p[t] = g[t+1].pointId
    label_rally = g[0].serverGetPoint  # rally-level

# Per-stroke feature tokenization
for f in cat_features:    Emb[f] = Embedding(vocab_f+1, d=24, pad=0)
for f in player_features: Emb[f] = Embedding(vocab_f+1, d=48, pad=0)
token_t = Linear(concat([Emb[f](X[t,f]) for all f]), d_model=192)
+= LearnedPosEmb[t]                                   # t ∈ [0, 64)

# Causal-masked Transformer encoder
h = TransformerEncoder(
        layers=4, heads=6, d_model=192, d_ff=512, dropout=0.15,
        causal_mask=True, norm_first=True
    )(token)                                          # (B, T, 192)

# 三個 head
logits_action[:,t] = Linear(192, 19)(h[:,t]) + action_mask     # ← EDA-2 fix
logits_point [:,t] = Linear(192, 10)(h[:,t])
h_pool             = masked_mean_over_T(h)
logits_rally       = MLP(192 → 192 → 1)(h_pool)

# action_mask: -30 at indices 15..18, 0 elsewhere
#   → softmax 機率在 15..18 為 ~1e-13 (effectively 0)
#   → 不用 -inf 是為了避免 PyTorch label-smoothing 內 mean log_softmax 爆炸 (exp02_inf_bug 驗證)

# Loss (inv_freq class-balanced CE)
L = 0.4 · CE(logits_action, y_action_next; w=inv_freq, ignore=-100)
  + 0.4 · CE(logits_point , y_point_next ; w=inv_freq, ignore=-100)
  + 0.2 · BCEWithLogits(logits_rally, y_serverGetPoint)
```

### 訓練 detail

| 項目 | 值 |
|---|---|
| Optimizer | AdamW |
| 學習率 | 3e-4 |
| weight decay | 0.05 |
| betas | (0.9, 0.95) |
| Scheduler | Cosine, warmup ratio 5% |
| Batch size | 128 |
| AMP | True (fp16 autocast) |
| Grad clip | 1.0 |
| Epochs | 30 |
| Val split | 10% stratified by `serverGetPoint`, seed=42 |
| `drop_end_marker` | **True** (EDA-1) |
| `unused_action_idx` | **[15, 16, 17, 18]** (EDA-2) |
| `action_mask` | -30 (avoid -inf × label_smoothing blowup) |

### 後處理：last-position-only macro-F1 threshold tuning

`src/reeval.py` 把 ckpt 在 **乾淨 val (drop_end_marker=True) + last-position-only** 上重新評估，並用 coordinate-ascent 找出最佳 per-class log-bias。推論時 `argmax(log p_c + bias_c)`。

> **token-avg vs last-only**：LB 上每個 rally 只要 1 個預測（最後 visible stroke 的 next-stroke）。token-avg F1 對 mid-rally 位置加權，bidirectional 模型還可能漏看未來。last-only 才是 LB-honest 指標。

### 相對於 baseline / exp01 的新貢獻（每項都可獨立 flag）

| flag | 預設 | 說明 |
|---|---|---|
| `data.drop_end_marker` | true | EDA-1 fix |
| `model.unused_action_idx` | [15,16,17,18] | EDA-2 fix |
| `model.use_causal` | true | 防止 train 時 future leak |
| `model.player_emb_dim` | 48 | gamePlayerId/OtherId 高維 embedding |

未啟用時回退原行為。

### LB-honest 結果（drop_end_marker=True val + last-only F1）

| Method | F1_action | F1_point | AUC | Final |
|---|---:|---:|---:|---:|
| 官方 baseline LSTM (推估) | 0.30 | 0.18 | 0.50 | 0.29 |
| exp01 Transformer (污染 train) | 0.5148 | 0.2180 | **0.0064** | 0.2944 |
| exp02 Transformer (清乾淨 train) | **0.5025** | **0.2057** | **0.9948** | **0.4823** |
| exp03 BiLSTM (bidir 漏看未來) | 0.0000 | 0.1948 | 0.9967 | 0.2773 |

**exp01 AUC 在乾淨 val 上反向到 0.006** 是因為它重度依賴「結束標記行」的 `last_is_server` 洩漏規則，剝離後完全錯邊。**exp02 才是 LB-honest 的 0.4823**。
**exp03 BiLSTM 是 dead-branch**：bidirectional 在 next-stroke 任務上會洩漏未來，必須改 unidirectional。

### 推論與 submission

```bash
python -m src.train --config configs/transformer_exp02.yaml --no_wandb
python -m src.reeval --ckpt experiments/exp02_endmarker_actionmask/best.pt --tag exp02
python -m src.infer  \
    --ckpt experiments/exp02_endmarker_actionmask/best.pt \
    --test dataset/test_new.csv \
    --sample dataset/sample_submission_filled.csv \
    --bias_action experiments/exp02_endmarker_actionmask/bias_action_lastonly.npy \
    --bias_point  experiments/exp02_endmarker_actionmask/bias_point_lastonly.npy \
    --out submission.csv
```

---

## 環境

```
~/miniconda3/envs/aicup2026/bin/python   # python 3.10
torch 2.6.0+cu124, pandas 2.3.3, numpy 2.2.6, scikit-learn 1.7.2
+ wandb, einops, lightgbm, catboost, xgboost, optuna, iterative-stratification
```

GPU 共享守則：本機 RTX 4090 ×1，特例允許獨占（≤2 GPU 時 1 張可用）。`src/utils.py::pick_gpu` 自動選最閒卡。

---

## 路線圖（下一批待開分支）

- `exp/04-length-aware`：truncation augmentation（match test length distribution）+ length-stratified val。
- `exp/05-logit-adjustment`：Menon 2021 LA-loss 替代 inv_freq CE，+ PolyLoss 配合。
- `exp/06-unidir-lstm`：修 exp03 的 bidirectional leak（unidirectional LSTM + cascade head）。
- `exp/07-lightgbm-tabular`：49 個手工 feature → LightGBM cascade（已備好 `src/features.py`）。
- `exp/08-swa-ema-soup`：SWA + EMA + greedy model soup（同架構多 seed）。
- `exp/09-coles-ssl-pretrain`：rally-level contrastive 預訓 encoder。
- `exp/10-ensemble`：所有有效分支 + LightGBM 加權 stack → final submission。
