# 2026 AI CUP — 桌球比賽逐拍預測

當前 `main` 狀態：**exp08 — 3 個 Transformer seed (42, 7, 31) + LightGBM 的 per-head probability-level ensemble + EDA-driven k=1 mask + last-position-only macro-F1 threshold tuning**

LB-honest val 分數（drop_end_marker=True + last-position-only F1, seed=42 stratified split, n=1313 rallies）：
- F1_action = **0.5147**, F1_point = **0.2313**, AUC = **0.9974**
- **Final = 0.4976**（exp02 單模型 0.4823；官方 baseline LSTM 預估 ~0.30）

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

## EDA 揭露的 4 個關鍵 bug / 洩漏（baseline、exp01 都中招）

1. **End-marker 假行污染** (`drop_end_marker=True`)：train 每 rally 末位是「結束標記」行，pointId=0 99.99%、actionId=0 13.6%。Baseline 拿這假行當「下一拍 label」訓練 → 18% labels 是垃圾。
2. **actionId 15-18 不可能出現於 next-stroke** (`unused_action_idx=[15,16,17,18]`)：發球種類只在 `strikeNumber=1`，下一拍永遠不是發球；softmax 強制 0 機率（用 -30 不用 -inf，避免 label smoothing 內 mean-log_softmax 爆炸）。
3. **k=1 (預測接發拍) 候選只有 10 類** (`postproc.apply_k1_mask`)：當 known_len=1 時，下一拍是接發 (strikeId=2)，actionId ∈ {1,3,4,6,7,8,9,10,11,12}。其他 5 個 (`{2,5,13,14}` + actionId=0) 在 test 推論時 zero-mask 並 renormalise。
4. **serverGetPoint = `last_is_server` 是 train-only 偽洩漏**：train 內 99.88% 可由「valid 末位拍打球者是否 == server」推出，但 test 沒有結束標記，此規則無效。LSTM/Transformer 若 over-fit 這條規則，剝離 end marker 後 AUC 會反向到 0.006（exp01 親自驗證）。

---

## Ours (current `main` = exp08 ensemble)

### 結構總覽

```
                      ┌─── TX seed 42 ─→ softmax_a, softmax_p, sigmoid_r ─┐
input rally (n-1 拍) ─┼─── TX seed  7 ─→ softmax_a, softmax_p, sigmoid_r ─┤
                      └─── TX seed 31 ─→ softmax_a, softmax_p, sigmoid_r ─┤
                                                                          │── per-head
                      ┌─── LGBM action ─→ softmax (19) ──────────────────┤   weighted
input hand-features ──┼─── LGBM point  ─→ softmax (10) ──────────────────┤   probability
                      └─── LGBM rally  ─→ sigmoid (1)  ──────────────────┘   averaging

→ apply k=1 + actionId=0 mask on action head
→ add per-class log-bias tuned on shared val
→ argmax_a, argmax_p, sigmoid_r → submission
```

權重（uniform-per-head，rally 不取 LGBM 因為 AUC 0.88 << 0.99）：

- `w_action = [1/4, 1/4, 1/4, 1/4]` 三個 TX + LGBM 等權
- `w_point  = [1/4, 1/4, 1/4, 1/4]`
- `w_rally  = [1/3, 1/3, 1/3, 0]`

### 單 Transformer 架構（exp02 系列，被 ensemble 重複使用）

```
特徵欄位:
  per-stroke categorical = [sex, handId, strengthId, spinId, pointId,
                            actionId, positionId, strikeId, scoreSelf,
                            scoreOther, strikeNumber]            # 11
  player                  = [gamePlayerId, gamePlayerOtherId]    # 2

# 訓練資料 (EDA-1 fix)
for each rally g in train:
    g = g.sort_values(strikeNumber)
    g = g.iloc[:-1]                  # 丟掉結束標記假行
    input[t] = g[t]                  ; t = 0..T_eff-2
    label_a[t] = g[t+1].actionId
    label_p[t] = g[t+1].pointId
    label_rally = g[0].serverGetPoint

# Per-stroke feature tokenization
for f in cat_features:    Emb[f] = Embedding(vocab_f+1, d=24, pad=0)
for f in player_features: Emb[f] = Embedding(vocab_f+1, d=48, pad=0)
token_t = Linear(concat([Emb[f](X[t,f]) for all f]), d_model=192)
+= LearnedPosEmb[t]                                   # t ∈ [0, 64)

# Causal-masked Transformer encoder
h = TransformerEncoder(
        layers=4, heads=6, d_model=192, d_ff=512, dropout=0.15,
        causal_mask=True, norm_first=True
    )(token)

# 三個 head
logits_action[:,t] = Linear(192, 19)(h[:,t]) + action_mask   # EDA-2 fix
logits_point [:,t] = Linear(192, 10)(h[:,t])
h_pool             = masked_mean_over_T(h)
logits_rally       = MLP(192 → 192 → 1)(h_pool)

L = 0.4 · CE(action; w=inv_freq) + 0.4 · CE(point; w=inv_freq)
  + 0.2 · BCEWithLogits(rally)
```

三個 seed 共用同一 train/val split（`val_split_seed=42` 寫死，與訓練 seed 解耦），只 randomise 模型 init + DataLoader shuffle。

### LightGBM 分支（exp05d，被 ensemble 重複使用）

- 特徵：49 個手工 tabular 特徵 (`src/features.py`)，每 (rally_uid, known_len=1..L_eff-1) 一列：
  - identifiers: sex, match, numberGame, rally_id
  - length: known_len, log_known_len, is_serve_only, is_first_two
  - score / 壓力: scoreSelf/Other_last, score_diff_last, score_sum_last, is_deuce, is_game_point
  - 球員: player_self/other_last, player_first_serve, next_striker, next_receiver
  - 末拍屬性: handId/strengthId/spinId/pointId/actionId/positionId/strikeId_last
  - lag (k=1,2,3): actionId, pointId, spinId, strengthId
  - bigrams: (actionId × actionId_prev), (pointId × pointId_prev)
  - 直方圖: cnt_a{0..18}, cnt_p{0..9}, cnt_sp/st/sk
  - 聚合: mean/max strength, mean spin, distinct_actions, distinct_points
- 三個獨立 LGBM（action 19-class, point 10-class with cascade, rally binary）
- 與 TX 共享 sklearn stratified val split (seed=42, eligible_uids), 保證 per-head ensemble 對齊
- LGBM 單獨 val: F1a=0.4337, F1p=0.2134, AUC=0.8842, Final=0.4373

### Post-hoc EDA mask (`src/postproc.py`)

```
for each test rally:
    if known_len == 1:                       # 27.5% of test
        zero out action_classes ∉ {1,3,4,6,7,8,9,10,11,12}
    zero out actionId == 0                   # never appears as next-stroke target
    renormalise softmax
```

### Per-class log-bias macro-F1 tuning (`src/evaluate.py`)

對 blended val 機率做 per-class log-bias coordinate-ascent，最大化 macro-F1。推論：`argmax(log p_c + bias_c)`。共 60 輪 coordinate descent over 19 (action) / 10 (point) classes × 31-grid bias values。

---

## 訓練 detail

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
| val_split_seed | 42 (固定，與訓練 seed 解耦) |
| val_size | 0.10 stratified by `serverGetPoint` |
| drop_end_marker | True |
| unused_action_idx | [15, 16, 17, 18] |
| action_mask 值 | -30 |
| Random seeds for ensemble | 42, 7, 31 |

---

## LB-honest 結果（drop_end_marker val + last-only F1，n=1313 rallies）

| Method | F1_action | F1_point | AUC | Final |
|---|---:|---:|---:|---:|
| 官方 baseline LSTM (推估) | ~0.30 | ~0.18 | ~0.50 | ~0.29 |
| exp01 Transformer (污染 train) | 0.5148 | 0.2180 | **0.0064** | 0.2944 |
| exp02 Transformer (clean) | 0.5025 | 0.2057 | 0.9948 | 0.4823 |
| exp04 Logit Adjustment (Menon'21) | 0.4841 | 0.2064 | 0.9964 | 0.4755 (dead) |
| exp03 BiLSTM (bidir leak) | 0.0000 | 0.1948 | 0.9967 | 0.2773 (dead) |
| exp05d LightGBM | 0.4337 | 0.2134 | 0.8842 | 0.4373 |
| exp06 seed=7 | 0.4883 | 0.2236 | 0.9955 | 0.4839 |
| exp06 seed=31 | 0.4827 | 0.2294 | 0.9960 | 0.4840 |
| exp07 length-aug | 0.4946 | 0.1961 | 0.9966 | 0.4756 (-0.007) |
| **exp08 ensemble (3 TX + LGBM)** | **0.5147** | **0.2313** | **0.9974** | **0.4976** |

第三名 public LB 線：0.5000954；val→LB 預估有 ±0.005~0.02 gap，當前 ensemble 已在線上下。

---

## 失敗（dead-branch）原因彙整

| 分支 | 失敗原因 |
|---|---|
| exp03 BiLSTM | bidirectional 在 next-stroke 任務上看得到未來 → token-avg F1p 假象 0.83，last-only F1a=0。改 unidirectional 留作 ensemble diversity 候選。 |
| exp04 Logit Adjustment | LA-loss (τ=1) 對 inv_freq weighted CE 沒有 net win, F1a 反而下降 1.84%。可能要結合 PolyLoss + DRW 兩階段 schedule 才能起 sense。 |
| exp02_inf_bug | action_mask=-inf 配上 PyTorch label_smoothing 內部 `-mean log_softmax` → CE 爆 +inf。改 -30 解決。 |
| exp06_seed1337 | 個別 seed 比 seed=42 差，加進 ensemble 也只持平。Greedy soup 直接拒絕。 |
| exp06_seed11 | 同上。 |
| exp06 multi-seed weight soup | 不同 seed 的 best.pt 落在不同 loss basin，uniform soup F1a 從 0.5 跌到 0.36。改用 probability-level prob ensemble 才有正面效果。 |
| exp07 length-aug | truncation augmentation (p=0.5) 沒有給 last-only val 帶來 net win, -0.007。可能要更激進的 schedule (early epochs 全長, 後期切短) 才有效。 |

---

## 環境

```
~/miniconda3/envs/aicup2026/bin/python   # python 3.10
torch 2.6.0+cu124, pandas 2.3.3, numpy 2.2.6, scikit-learn 1.7.2
+ wandb, einops, lightgbm, catboost, xgboost, optuna, iterative-stratification
```

GPU 共享守則：本機 RTX 4090 ×1，特例允許獨占（≤2 GPU 時 1 張可用）。`src/utils.py::pick_gpu` 自動選最閒卡。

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

### 2. 訓練 3 個 Transformer seeds (共享 val=42 split)

```bash
PY=~/miniconda3/envs/aicup2026/bin/python
for SEED in 42 7 31; do
  OUT=experiments/exp06_seed$SEED
  if [ $SEED = 42 ]; then OUT=experiments/exp02_endmarker_actionmask; fi
  mkdir -p $OUT
  EXEC_TAG=$(date +%Y%m%d_%H%M%S) $PY -m src.train \
    --config configs/transformer_exp02.yaml --seed $SEED --epochs 30 \
    --no_wandb --out_dir $OUT
done
```

### 3. 訓練 LightGBM (與 TX 共享 val split)

```bash
$PY -m src.lgbm --out_dir experiments/exp05d_lgbm_eligible_split --cascade
```

### 4. 產出 final ensemble submission

```bash
$PY -m src.multi_ensemble \
  --tx_ckpt experiments/exp02_endmarker_actionmask/best.pt \
            experiments/exp06_seed7/best.pt \
            experiments/exp06_seed31/best.pt \
  --lgbm_dir experiments/exp05d_lgbm_eligible_split \
  --apply_k1_mask --apply_zero_mask \
  --out_dir experiments/exp08_ensemble_best

cp experiments/exp08_ensemble_best/submission.csv submission.csv
```

### 5. (Optional) Honest 再評估任意 ckpt

```bash
$PY -m src.reeval --ckpt experiments/exp02_endmarker_actionmask/best.pt --seed 42 --apply_k1_mask --apply_zero_mask
```

GPU 訓練：~55 秒 per TX seed × 3 + ~70 秒 LGBM + ~150 秒 ensemble = 約 6 分鐘從零產生完整 submission。

---

## 路線圖（下一批可開分支）

- `exp/09-cv5-ensemble`：5-fold CV 取代多 seed，每 fold OOF 預測 → stacking。
- `exp/10-distillation`：把 ensemble 當 teacher，distill 出單一 student model。
- `exp/11-unidir-lstm`：修 exp03 為 unidirectional + Aux fwd，加進 ensemble。
- `exp/12-coles-ssl-pretrain`：rally-level contrastive 預訓 + 微調。
- `exp/13-larger-tx`：d_model=256 + layers=6 + 80 epochs + SWA。
- `exp/14-cv-lgbm-feature-eng`：30+ 額外 hand-features + 5-fold CV stacking。
