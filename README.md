# 2026 AI CUP — 桌球比賽逐拍預測

當前 `main` 狀態：**exp01 (Transformer encoder + 加權 CE + threshold tuning)**, val Final raw=**0.4634** / tuned=**0.4922** (baseline LSTM 0.4036)。

本檔僅描述「Ours 相對於 baseline 的修改」。所有歷史在 `git log --all --graph --oneline`。

---

## 任務概述

對每一個 `rally_uid`（一回合），輸入該回合所有歷史拍 (`strikeNumber=1..T-1`) 的脈絡特徵，預測第 T 拍（=「下一拍」）：

| 欄位 | 意義 | 任務型態 | 評分 |
|---|---|---|---|
| `actionId` | 球種類別（19 類） | 序列下一步多分類 | macro-F1 × 0.4 |
| `pointId`  | 落點區域（10 類）   | 序列下一步多分類 | macro-F1 × 0.4 |
| `serverGetPoint` | 該回合是否由發球方得分 | rally-level 二分類 | AUC × 0.2 |

資料：`dataset/train.csv`（14,995 rallies, 84,707 strokes), `dataset/test_new.csv` (1,845 rallies, 5,668 strokes, **無 actionId/pointId label**)。

---

## Baseline (reference) 概念

官方 baseline 用 1 層單向 LSTM，所有類別特徵走 padding-aware embedding，序列輸出餵兩個 token-level head 預測下一拍 action / point，序列均值池化餵 rally head 預測 serverGetPoint。Class-weighted CE 處理長尾，3 epochs，val Final = 0.4036。

---

## Ours (current `main` = exp01)

**核心架構：StrokeTransformer + per-feature tokenization + 後驗 log-bias 校正**

```
特徵欄位:
  per-stroke categorical = [sex, handId, strengthId, spinId, pointId,
                            actionId, positionId, strikeId, scoreSelf,
                            scoreOther, strikeNumber]            # 11
  player                  = [gamePlayerId, gamePlayerOtherId]    # 2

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
logits_action[:,t] = Linear(192, 19)(h[:,t])          # token-level
logits_point [:,t] = Linear(192, 10)(h[:,t])          # token-level
h_pool             = masked_mean_over_T(h)            # rally-level
logits_rally       = MLP(192 → 192 → 1)(h_pool)

# Loss (inverse-freq class-balanced CE, 與 baseline 同形但搬到三 head)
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
| Val split | 10% stratified by `serverGetPoint>0.5`, seed=42 |
| Seed | 42 |

### 後處理：plug-in log-bias 校正（Koyejo et al. 2014）

對 best-epoch val softmax 機率做 per-class **bias coordinate-ascent**，最大化 macro-F1。在推論時：`argmax(log p_c + bias_c)`。等於是 free-lunch 的最後一哩。實作見 `src/evaluate.py::threshold_optimize_per_class`。

### 相對於 baseline 的「contributions」（每項都可獨立 flag-開關，未啟用回退）

1. **Transformer encoder** 取代 1 層單向 LSTM (flag: `model.arch=stroke_transformer`)
2. **Per-feature embedding + 線性投影** 到 d_model（取代 simple concat）
3. **Player ID embedding** (gamePlayerId / OtherId)，dim=48
4. **Causal self-attention**（避免訓練 label shift 時的視覺洩漏）
5. **Inverse-freq class-balanced CE**（對 action/point 兩 head）
6. **AdamW + Cosine warmup + AMP + grad clip**
7. **Per-class log-bias macro-F1 校正**（推論期套用）

### 量化結果（local val, 10% split, seed=42）

| Method | F1_action | F1_point | AUC | Final |
|---|---:|---:|---:|---:|
| Baseline LSTM (3 ep) | 0.3175 | 0.1942 | 0.9947 | 0.4036 |
| **Ours (Transformer, raw best ep24)** | 0.4349 | 0.2242 | 0.9988 | **0.4634** |
| **Ours (Transformer, log-bias tuned)** | **0.4844** | **0.2467** | 0.9988 | **0.4922** |

### 推論與 submission

```bash
python -m src.train --config configs/transformer_ce.yaml --no_wandb
python -m src.infer  \
    --ckpt experiments/exp01_transformer_ce/best.pt \
    --test dataset/test_new.csv \
    --sample dataset/sample_submission_filled.csv \
    --bias_action experiments/exp01_transformer_ce/bias_action.npy \
    --bias_point  experiments/exp01_transformer_ce/bias_point.npy \
    --out submission.csv
```

---

## 已知 val→LB 警告（給後續分支用）

EDA 發現（`literature/eda_report.md`）：

- Train 每 rally 末位是「結束標記」假行，pointId=0 99.99%。**目前 pipeline 把它當下一拍 label，~18% labels 是垃圾**。修正在 exp02 規劃中。
- actionId 15-18 在 next-stroke 永遠不出現（發球只在 stroke 1）。應 mask logits。
- Test 序列嚴重短：mean=3.07，27.5% 只有 1 拍可見，70% ≤ 3 拍。
- Player overlap：54% test rally 含 train 未見玩家。
- serverGetPoint val AUC=0.999 是假象：99.88% train 可由 last-striker 推出（end-marker 後遺症），但 test 沒有 end marker，LB AUC 預估會跌很多。

---

## 環境

```
~/miniconda3/envs/aicup2026/bin/python   # python 3.10
torch 2.6.0+cu124, pandas 2.3.3, numpy 2.2.6, scikit-learn 1.7.2
+ wandb, einops, lightgbm, catboost, xgboost, optuna, iterative-stratification
```

GPU 共享守則（`claude.md`）：本機 RTX 4090 ×1，特例允許獨占（≤2 GPU 時 1 張可用）。`src/utils.py::pick_gpu` 自動選最閒卡。

---

## 重現步驟

### 1. Sample submission 補 rally_uid

```bash
~/miniconda3/envs/aicup2026/bin/python - <<'PY'
import pandas as pd
test = pd.read_csv("dataset/test_new.csv")
uids = sorted(test["rally_uid"].unique())
pd.DataFrame({"rally_uid": uids, "actionId": 0, "pointId": 0,
              "serverGetPoint": 0.0}).to_csv("dataset/sample_submission_filled.csv", index=False)
PY
```

### 2. 訓練 + 推論

```bash
~/miniconda3/envs/aicup2026/bin/python -m src.train \
  --config configs/transformer_ce.yaml --no_wandb

~/miniconda3/envs/aicup2026/bin/python -m src.infer \
  --ckpt experiments/exp01_transformer_ce/best.pt \
  --test dataset/test_new.csv \
  --sample dataset/sample_submission_filled.csv \
  --bias_action experiments/exp01_transformer_ce/bias_action.npy \
  --bias_point  experiments/exp01_transformer_ce/bias_point.npy \
  --out submission.csv
```

GPU 訓練：~55 秒（30 epochs，4090，AMP）。

---

## 路線圖（下一批分支）

- `exp/02-end-marker-fix`：修 EDA-1 的 label 污染 + EDA-2 的 actionId 15-18 logit mask。
- `exp/03-bilstm-cascade`：BiLSTM + 多頭注意力池化 + cascade head (point cond. on action softmax)。
- `exp/04-length-aware`：truncation augmentation（match test length distribution）+ length-stratified val。
- `exp/05-lightgbm-tabular`：49 個手工 feature → LightGBM cascade，做 ensemble 異質成員。
- `exp/06-logit-adjustment`：Menon 2021 LA-loss 替代 CE（+ PolyLoss 配合）。
- `exp/07-coles-ssl-pretrain`：rally-level contrastive 預訓 encoder（CoLES 風格）。
- `exp/08-swa-ema`：SWA + EMA + greedy model soup。
- `exp/09-uwso-cagrad`：UW-SO + CAGrad multi-task 自動權重。
- `exp/10-ensemble`：Transformer + BiLSTM + LightGBM 加權 stack。
