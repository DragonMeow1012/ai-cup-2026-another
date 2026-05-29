# 2026 AI CUP — 桌球逐拍預測

當前工作分支 `exp/13-honest-eval`:**重置回 v0-baseline,建立「可信本地評估(honest eval)」作為一切優化的地基。**

> 為什麼重來:前一條 exp01–12 線本地 Final 衝到 0.4976,實際 LB 只有 **0.2342**(比官方 baseline 0.29 還差)。
> 死因是本地評估與 LB 的「出題分布」完全不同(見下「教訓」)。該線完整保留於 tag `archive/exp01-12-eval-artifact`
> 與分支 `dead/exp01-12-line`,**不刪除**。

---

## 任務(來自官方 baseline 投影片)

每個 `rally_uid`(一回合)給定前 k 拍的序列,預測:

| 目標 | 欄位 | 型態 | 評分 |
|---|---|---|---|
| 1 | `actionId` | 第 k+1 拍(下一拍)球種,多分類 | macro-F1 × 0.4 |
| 2 | `pointId`  | 第 k+1 拍落點,多分類 | macro-F1 × 0.4 |
| 3 | `serverGetPoint` | 整個 rally 發球方是否得分,二分類 | AUC × 0.2 |

`Final = 0.4·macroF1(action) + 0.4·macroF1(point) + 0.2·AUC(serverGetPoint)`

---

## 資料結構真相(三個檔案的關係)

| | train.csv | test_new.csv | train2.csv |
|---|---|---|---|
| 角色 | 練習題(附答案) | 考卷(挖空) | 舊版 test,洩漏部分答案 |
| rally 數 | 14,995 | 1,845(=提交數) | 1,236 |
| match(場次) | 一批球員 | **另一批球員(與 train 不重疊)** | test_new 的子集 |
| 每 rally 拍數 | 完整,中位數 4–5 | **只給前段,中位數 2** | 同 test_new |
| `serverGetPoint` | ✅ | ❌(要預測) | ✅(**洩漏 67% test 答案**) |

**關鍵事實**(決定整個方法設計):
1. **train / test_new 的 match 完全互斥** → 本地 CV 必須以 **match 分組**,否則洩漏球員風格、虛高。
2. **test 是很短的 prefix**(中位數 2 拍,27.5% 只給 1 拍) → 要預測 rally **早期**的下一拍。
3. **每 rally 末列是結束拍**:`pointId=0`(99.99%,「無落點/球結束」),但 `actionId` 86% 非 0(記錄終結球種)。`pointId=0` 是合法類別,不是垃圾。test 的「下一拍」有時正是此結束拍。
4. **train2 = 舊 test.csv,洩漏 serverGetPoint**:官方允許用但警告過度依賴傷 Private。策略:只做 **post-hoc override**(不餵入訓練),最終以 LB 驗證。

---

## 教訓:前一條線為何本地 0.4976 → LB 0.2342

- **AUC 假象**:舊 val 把(近乎完整的)rally 餵給 serverGetPoint head → 用「最後一拍是誰打的」幾乎能反推勝負 → AUC=0.997。但 test 只有 2 拍 prefix,真實 AUC≈0.58。光此項虛高 ≈0.08。
- **F1 假象**:舊 val 用 last-position-only 評,等於預測「結尾拍」(殺球/失誤,好猜);test 要預測 rally 早期拍,難得多。
- **負遷移**:所有後處理(threshold/mask/log-bias)都對這個假 val 過擬合,套到 test 反而 < baseline。

---

## Ours:可信本地評估(`src/honesteval.py`)

嚴格複刻 LB 出題方式,讓「本地漲 = 真的漲」:

```
1. match-level KFold        # 以 match 分組 hold out,複刻 train/test 互斥
2. prefix 只用真實拍         # 剝掉結束拍當輸入(test prefix 末列 pointId=0 僅 0.6%)
3. prefix 截斷             # 每 rally 截到長度 k(1<=k<=R),k 抽自真實 test prefix 長度分布
4. 預測標的可為結束拍       # 第 k+1 拍;k==R 時標的=結束拍(含 pointId=0),對齊 test
5. serverGetPoint 只看 prefix # 杜絕「看結尾反推勝負」的洩漏
6. 官方 metric            # 0.4·macroF1_a + 0.4·macroF1_p + 0.2·AUC
```

**驗收(錨定 LB 0.29)**:官方 baseline LSTM(`python -m src.run_baseline --folds 5`):

| 指標 | baseline honest-eval (5-fold) |
|---|---:|
| F1_action | 0.270 ± 0.005 |
| F1_point  | 0.150 ± 0.004 |
| AUC       | 0.578 ± 0.006 |
| **Final** | **0.283 ± 0.002** |

→ **本地 0.283 ≈ LB 0.29**,eval 可信。AUC≈0.58(近隨機)印證 baseline 無法從短 prefix 預測勝負——正是前一條線 AUC 0.997 假象的反面。

---

## Ablation 追蹤表(每個優化在 honest-eval 上的增量;有效才併入)

| 版本 | F1_action | F1_point | AUC | Final | Δ vs baseline | 決定 |
|---|---:|---:|---:|---:|---:|---|
| 官方 baseline LSTM | 0.270 | 0.150 | 0.578 | **0.283** | — | 地基 |

(後續每個 `--toggle` 一列,失敗的標 dead 但保留紀錄)

---

## 知識庫(`literature/`,優化時隨時查閱)

- `kb_competition.md` — 同類競賽(CoachAI Badminton / MuLMINet / DyMF)、3 個公開 repo 皆「序列模型 + GBDT probability ensemble」、player embedding、action→point cascade、每日 3 次提交。
- `kb_table_tennis.md` — 前 3 拍決定 56% 得分、發球先攻勝率 48.7% vs 接發 12%、球種轉移矩陣、旋轉制約、男女打法差異;20 條「領域知識→特徵」對照。
- `kb_kaggle.md` — GroupKFold(match)、OOF 上調 threshold、imbalance(class_weight/logit-adjust)、短序列 GBDT 常勝、leak 安全用法、ensemble/校準;Top-10 必試清單。

---

## 環境

```
/home/jamessu/miniconda3/envs/aicup2026/bin/python   # py3.10, torch2.6+cu124, pandas, sklearn, lightgbm/catboost/xgboost, optuna, wandb
```
GPU:2 張 RTX 4090。共享守則:用空閒卡(通常 GPU0,`CUDA_VISIBLE_DEVICES=0`),保留另一張給他人。

## 重現

```bash
PY=/home/jamessu/miniconda3/envs/aicup2026/bin/python
CUDA_VISIBLE_DEVICES=0 $PY -m src.run_baseline --folds 5 --epochs 3   # 校準:應得 Final ≈ 0.283
```

---

## 路線圖(每次一個小優化,honest-eval 驗證,有效才留;目標 Final ≥ 0.45)

依知識庫槓桿排序:
1. `--drop_end_marker`:訓練剝結束拍垃圾 label
2. action 候選遮罩(發球種不可能當 next-stroke)
3. **手工 lag/transition/aggregation 特徵 + GBDT**(短序列常勝序列模型,預期最大引擎)
4. action→point cascade decoding
5. serverGetPoint 專用 prefix 模型(honest AUC)+ train2 post-hoc override(Public 大槓桿)
6. probability-level ensemble + OOF threshold tuning
