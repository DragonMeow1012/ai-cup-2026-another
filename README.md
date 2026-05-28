# 2026 AI CUP — 桌球比賽逐拍預測

當前 `main` 狀態：**Baseline 重現完成、線上提交格式通過驗證**（尚未開始 Ours 變體）。本 README 描述 baseline 重現所需的最小資訊；當第一個 Ours 分支併回時，此檔會被改寫為「相對於 baseline，最新 Ours 的修改」。

---

## 任務概述

對每一個 `rally_uid`（一回合），輸入該回合所有歷史拍 (`strikeNumber=1..T`) 的脈絡特徵，預測：

| 欄位 | 意義 | 任務型態 |
|---|---|---|
| `actionId` | 下一拍動作類別（19 類） | 序列下一步多分類 |
| `pointId`  | 下一拍落點區域（10 類） | 序列下一步多分類 |
| `serverGetPoint` | 該回合是否由發球方得分 | rally-level 二分類 |

評分：`Final = 0.4·F1_action + 0.4·F1_point + 0.2·AUC_serverGetPoint`。

資料：`dataset/train.csv`（含 label），`dataset/test_new.csv`（無 label），`dataset/sample_submission.csv`（官方提供，**僅 header**）。

---

## Baseline 演算法（概念與偽碼）

Multi-task 單向 LSTM，所有類別特徵走 padding-aware embedding，序列輸出餵兩個 token-level head 預測下一拍 action / point，序列均值池化餵 rally head 預測 serverGetPoint。

```
特徵欄位 F = [sex,handId,strengthId,spinId,pointId,actionId,
              positionId,strikeId,scoreSelf,scoreOther,strikeNumber]   # 11 個整數欄

# Embedding
for f in F:
    Emb[f] = Embedding(num_tokens_f + 1, d=16, padding_idx=0)
x_t = concat([ Emb[f](X[:,t,f]) for f in F ])               # (B, T, 11*16)

# LSTM
h = LSTM(input=11*16, hidden=128, layers=1, dropout=0.2, bidirectional=False)(x_t)
h = Dropout(0.2)(h)

# Heads
logits_action[:,t] = Linear(128 → 19)(h[:,t])               # token-level
logits_point [:,t] = Linear(128 → 10)(h[:,t])               # token-level
h_pool         = masked_mean_over_T(h)                       # rally-level
logits_rally   = Linear(128 → 1)(h_pool)

# Loss（class-weighted CE 處理長尾）
L = 0.4 * CE(logits_action, y_action_next; weight=inv_freq, ignore=-1)
  + 0.4 * CE(logits_point , y_point_next ; weight=inv_freq, ignore=-1)
  + 0.2 * BCEWithLogits(logits_rally, y_serverGetPoint)
```

訓練 detail：Adam lr=1e-3、batch 64、3 epochs、grad clip 1.0、val 切 10%（依 `serverGetPoint>0.5` stratify）、seed 42。
推論時對 test 每個 rally，取最後一個有效時間步的 logits 做 argmax 當下一拍預測，rally head 走 sigmoid 當機率。

---

## 環境

**conda env `aicup2026`** 在本機 `~/miniconda3` 之下。

| 套件 | 版本 |
|---|---|
| Python | 3.10 |
| torch  | 2.6.0+cu124 (CUDA 12.4) |
| pandas | 2.3.3 |
| numpy  | 2.2.6 |
| scikit-learn | 1.7.2 |

```bash
# 一次性建環境
~/miniconda3/bin/conda create -n aicup2026 python=3.10 -y
~/miniconda3/envs/aicup2026/bin/pip install torch --index-url https://download.pytorch.org/whl/cu124
~/miniconda3/envs/aicup2026/bin/pip install pandas numpy scikit-learn
```

GPU：依 `claude.md` 共享規則，每次跑 GPU 工作至少留一張卡完全閒置。本機僅 1 張 RTX 4090，故 baseline 在此單機上獨占使用該卡（特例：機台 ≤2 張 GPU 時允許）。

---

## 重現步驟

### 已知資料坑：`sample_submission.csv` 是空的

官方 `dataset/sample_submission.csv` 只有 header、沒有任何 `rally_uid` 列，導致 baseline 末段的 `merge(pred_df, on="rally_uid")` 全空。

→ **不動 baseline 程式碼**，改用 `test_new.csv` 自動生成具備正確 rally_uid 的 sample 模板：

```bash
~/miniconda3/envs/aicup2026/bin/python - <<'PY'
import pandas as pd
test = pd.read_csv("dataset/test_new.csv")
uids = sorted(test["rally_uid"].unique())
pd.DataFrame({"rally_uid": uids, "actionId": 0, "pointId": 0,
              "serverGetPoint": 0.0}).to_csv("dataset/sample_submission_filled.csv", index=False)
PY
```

### 跑 baseline 訓練 + 推論

```bash
~/miniconda3/envs/aicup2026/bin/python "baseline code.py" \
  --train  dataset/train.csv \
  --test   dataset/test_new.csv \
  --sample dataset/sample_submission_filled.csv \
  --out    submission.csv
```

### 修正欄位順序（baseline 輸出欄序不符官方規範）

baseline 寫出的 csv 欄序為 `rally_uid,serverGetPoint,pointId,actionId`，但官方規範是 `rally_uid,actionId,pointId,serverGetPoint`。提交前必修：

```bash
~/miniconda3/envs/aicup2026/bin/python - <<'PY'
import pandas as pd
sub = pd.read_csv("submission.csv")[["rally_uid","actionId","pointId","serverGetPoint"]]
sub.to_csv("submission.csv", index=False)
PY
```

---

## 驗證集量化結果（local val，10% stratified split, seed=42）

| Epoch | train_loss | val_loss | F1_action | F1_point | AUC | Final |
|------:|-----------:|---------:|----------:|---------:|----:|------:|
| 1 | 1.8441 | 1.6710 | 0.2962 | 0.1765 | 0.8367 | 0.3564 |
| 2 | 1.6494 | 1.5839 | 0.3203 | 0.1946 | 0.9826 | 0.4025 |
| 3 | 1.5734 | 1.5369 | 0.3175 | 0.1942 | 0.9947 | **0.4036** |

線上：[submission.csv](submission.csv) 1845 列（= test_new 全部 rally_uid），格式驗證通過。

---

## 後續分支規劃（待開）

`claude.md` 規定每個新貢獻必須以 flag 可開關、未啟用時回退原行為。先列出後續分支候選（依重要性排序）：

1. **更長訓練 + early stopping**：3 epochs 收斂不足，val_loss 還在降。
2. **損失權重重新分配**：AUC 已飽和 0.99，把 rally head 權重從 0.2 → 0.05，省下分給 F1 兩 head。
3. **架構升級**：Bi-LSTM / Transformer encoder、player embedding、cross-rally context。

每個分支結果合併回 `main` 時，本 README 整段重寫，僅保留「最新 Ours vs baseline」的差異敘述。
