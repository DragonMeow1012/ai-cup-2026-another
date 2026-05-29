# Kaggle 競賽技巧知識庫 — 桌球逐拍預測

> 競賽設定：多任務（actionId 多分類 + pointId 多分類 + serverGetPoint 二分類），評分 = 0.4·macro-F1(action) + 0.4·macro-F1(point) + 0.2·AUC(serverGetPoint)，test 為短 prefix，train/test 群組互斥，提交額度極少。

---

## 1. macro-F1 最佳化

### 1.1 macro-F1 的本質特性

macro-F1 = 各類別 F1 的**無加權平均**，每類貢獻相等，不論樣本量多寡。這使它對稀有類特別敏感：某類 F1 從 0 跳到 0.1，對整體分數的貢獻與多數類一樣大。

在類別不平衡下，模型傾向於「放棄」稀有類（只要多數類預測正確，accuracy 已很高）。macro-F1 的無加權性質讓稀有類的誤失直接拉低分數，無法被多數類補回。

> 參考：[The Ultimate F1 Score Guide for Imbalanced Classes](https://www.numberanalytics.com/blog/f1-score-imbalanced-classes-guide)、[Understanding the Macro F1-Score in Multi-Class Classification](https://medium.com/@sushma.mullamuri420/understanding-the-macro-f1-score-in-multi-class-classification-21ca00c200da)

### 1.2 per-class threshold 調整（後處理）

**方法**：訓練完成後，把 softmax 機率分解成「One-vs-Rest」的 K 個二元問題，對每類獨立搜尋最佳閾值 τ_k，使該類的 F1 最大。最終預測規則從 argmax 改為：在 prob_k > τ_k 的類別中取 prob 最高者（或用 prob_k / τ_k 比值的 argmax）。

**關鍵：必須在獨立 OOF（Out-of-Fold）上調，絕對不能在最終 val set 上調**。

- 正確做法：K-fold 訓練，每個 fold 產生 OOF 機率，彙整後在整個訓練集的 OOF 機率上搜尋 τ_k（格點搜尋或 Nelder-Mead）。
- 錯誤做法：在同一批 val data 上同時調整閾值再評估，導致過擬合 val set，上 LB/Private 掉分。
- 額外保護：用 5-fold OOF 調完 τ 之後，可再跑一個 held-out fold 確認閾值是否穩定（σ 小才信任）。

> 參考：[Optimal Thresholding of Classifiers to Maximize F1 Measure (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4442797/)、[Threshold optimization for F measure (ScienceDirect)](https://www.sciencedirect.com/science/article/abs/pii/S003132032030056X)、[A Gentle Introduction to Threshold-Moving (MLM)](https://machinelearningmastery.com/threshold-moving-for-imbalanced-classification/)

### 1.3 class imbalance 處理手段比較

| 方法 | 原理 | 對 macro-F1 效果 | overfit 風險 | 適用情境 |
|------|------|-----------------|-------------|---------|
| **class_weight='balanced'** | 依逆頻率給各類 loss 加權 | 穩定提升稀有類 recall | 低 | 快速基線，GBT/sklearn |
| **focal loss** (γ≥2) | 對難樣本動態加大 loss，抑制易樣本 | 中～高，但效果不如 class weight 穩定 | 中 | 神經網路，分布極度長尾 |
| **logit adjustment** | 訓練時將類先驗頻率從 logit 中扣除 | 理論最優，tail class 改善顯著 | 低 | 需要估計 class prior |
| **re-sampling（oversample/undersample）** | 調整資料比例 | 中，需配合 GroupKFold 避免洩漏 | 中（oversample 可能 overfit） | 適合 GBDT |
| **label-aware loss (LDAM)** | 依標籤頻率設類別相關 margin | 高（長尾 benchmark SOTA 之一） | 低～中 | 神經網路多分類 |

重點：**reweighting loss > 後處理 threshold** 在訓練穩定性上更好；兩者結合往往最強。Logit adjustment 在有可靠 class prior 時理論最優。

> 參考：[Improved Balanced Classification with Grounded Loss Functions (arXiv 2512)](https://arxiv.org/pdf/2512.23947)、[Focal Loss for Imbalanced Classification](https://www.abhik.ai/concepts/losses/focal-loss)、[Logit Adjustment for Long-tailed Visual Recognition (arXiv 2305)](https://arxiv.org/pdf/2305.10648)、[Multi-class classification with focal loss (DLology)](https://www.dlology.com/blog/multi-class-classification-with-focal-loss-for-imbalanced-datasets/)

---

## 2. 可信 CV 設計

### 2.1 GroupKFold — 必須以 match 分組

本題 train/test 群組（比賽場次）互斥，若用隨機 KFold，同一場比賽的 rally 可能出現在訓練和驗證集，導致嚴重資訊洩漏（group leakage），讓 CV 虛高。

**正確做法**：

```python
from sklearn.model_selection import GroupKFold
gkf = GroupKFold(n_splits=5)
for train_idx, val_idx in gkf.split(X, y, groups=match_id):
    ...
```

- 每個 fold 的 val set 只含 train set 沒見過的 match。
- 若 class distribution 在各 match 間差異大，改用 `StratifiedGroupKFold`（scikit-learn 1.1+）。

> 參考：[IEEE LGBM with GroupKFold CV (Kaggle)](https://www.kaggle.com/code/kyakovlev/ieee-lgbm-with-groupkfold-cv)、[GroupKFold and Stratified GroupKFold (Kaggle)](https://www.kaggle.com/code/reighns/groupkfold-and-stratified-groupkfold-efficientnet)、[Stratified Group K-Fold Guide](https://insightful-data-lab.com/2025/08/24/stratified-group-k-fold/)

### 2.2 讓 CV 對齊 LB — 分析 test prefix 特性

test set 是每 rally 的 **前 N 拍 prefix**（而非完整序列），因此 CV 也要模擬：
1. **截斷 val 序列**：val fold 的每條 rally 僅使用前 N 拍（N 分布對齊 test 的 prefix length 分布）。
2. **不能用 val rally 尾端的資訊**（如 rally 最終勝負）作為特徵，因為 test 拿不到。
3. 確保特徵工程時沒有「未來洩漏」（e.g., 同 rally 後面的拍資訊洩漏到當前特徵）。

### 2.3 CV 與 LB 不一致時的診斷流程

| 症狀 | 可能原因 | 診斷方法 |
|------|---------|---------|
| CV 高 LB 低 | 訓練特徵洩漏未來 / GroupKFold 未正確設定 / val set 太小 | 重新檢查特徵工程時間順序；改用更嚴格 GroupKFold |
| CV 低 LB 高 | test 分布與 train 不同，test 剛好簡單；或 val fold 選了偏難的 match | adversarial validation；檢查 fold 組成 |
| CV 穩定但 LB 隨機波動 | public test set 太小導致高方差 | Trust CV；不要追 LB |

### 2.4 Adversarial Validation

訓練一個分類器區分 train vs test 樣本。

```python
train['is_test'] = 0
test['is_test'] = 1
df_all = pd.concat([train, test])
# 用 LightGBM 或 LogisticRegression 預測 is_test，評估 AUC
```

| AUC | 解讀 |
|-----|------|
| ~0.50 | 無分布差異，CV 可信 |
| 0.60–0.70 | 中等差異，需審查特徵 |
| >0.70 | 嚴重差異，CV 可能失準 |

找出 adversarial classifier 重要性最高的特徵，考慮刪除或轉換，再重評 AUC。

> 參考：[What is Adversarial Validation (Kaggle Notebook)](https://www.kaggle.com/code/carlmcbrideellis/what-is-adversarial-validation)、[IGNV Adversarial Validation CV/LB Differences (Kaggle)](https://www.kaggle.com/code/ajcostarino/ignv-adversarial-validation-cv-lb-differences/data)、[Adversarial Validation in Geospatial ML (arXiv 2404)](https://arxiv.org/pdf/2404.12575)

---

## 3. 避免 Public/Private 過擬合

### 3.1 提交額度極少時的策略

本題 1–3 次/天，是「Trust CV」策略的強制情境。

1. **一次提交只驗一個假設**：每次 submission 對應清楚記錄的模型版本和 CV 分數，確認 CV→LB 差距穩定（delta 不超過 1–2%）。
2. **不追 LB 小數點**：LB 分數的標準誤差可能遠大於你優化的幅度，特別是 public test 樣本少時。
3. **final submission 選 CV 最高而非 LB 最高**：競賽史上大量案例，winner 只提交 2 次，靠 CV 改進；追 LB 者在 Private reveal 掉名次。
4. **多樣性 vs 最高分的取捨**：若提交次數還剩 1 次，選 2 個提交：(a) CV 最高，(b) 與 (a) 預測差異最大但 CV 次高。

> 參考：[Kaggle Handbook: Survive a Shake-up (Medium)](https://medium.com/global-maksimum-data-information-technologies/kaggle-handbook-fundamentals-to-survive-a-kaggle-shake-up-3dec0c085bc8)、[Overfitting the Leaderboard (Kaggle Notebook)](https://www.kaggle.com/code/caseyftw/overfitting-the-leaderboard)、[Model Selection Tips (MLM)](https://machinelearningmastery.com/model-selection-tips-from-competitive-machine-learning/)

### 3.2 資料洩漏（leaked serverGetPoint）的正確用法

本題官方確認：test 檔洩漏了 67% rally 的 `serverGetPoint` 真值；官方可用，但警告過度依賴傷 Private。

**安全用法（post-hoc override）**：

- 訓練時**不**使用 leaked label（模型對 serverGetPoint 學正常訊號）。
- 在最終提交時，對已知 leaked label 的 rally 直接覆蓋預測值為 leaked 真值（100% 正確率）。
- 對沒有 leaked label 的 33% rally，依賴模型預測。
- 分析 leaked vs non-leaked rally 的分布差異，若 non-leaked 分布偏難或偏易，調整模型。

**危險用法（訓練時使用）**：

- 將 leaked label 當作 training feature/target：會使模型在 private set（無 leak）時失去泛化能力，且破壞 serverGetPoint 與 actionId/pointId 的多任務聯合學習訊號。

**量化 override 增益**：
- 假設模型在 serverGetPoint AUC=0.70，leaked 67% rally 若 AUC 提升至 1.0，加權增益 ≈ 0.67×(1.0–0.70) × 0.2(在總分中的權重) = 約 +0.04 整體分。
- Private test 若洩漏比例降低，real gain 可能小很多。

> 參考：[Climbing the Kaggle Leaderboard by Exploiting the Log-Loss Oracle (arXiv 1707)](https://arxiv.org/pdf/1707.01825)、[Understanding and Preventing Data Leakage (Kaggle)](https://www.kaggle.com/general/513005)

---

## 4. 序列多任務建模

### 4.1 GBDT vs 神經網路（Transformer/LSTM/GRU）的取捨

在**短序列（< 20 拍）+ 多分類 + 有限資料**的設定下：

| 維度 | GBDT（LGB/XGB/CatBoost） | Seq. Model（LSTM/Transformer） |
|------|------------------------|-------------------------------|
| 資料量需求 | 低（數千 rally 就有效） | 高（不足時需 pretrain/regularize） |
| 特徵工程 | 必須手動（lag、transition） | 可自動學習但短序列優勢弱 |
| 訓練速度 | 快（分鐘） | 慢（需 GPU） |
| 解釋性 | SHAP 易用 | 難 |
| 多任務 | 需各自訓練或 MTL wrapper | 天然共享 encoder |
| 短序列效果 | 通常勝出 | 長序列（>50步）才有優勢 |
| 組合 | 可當 meta-learner 或 stack | 提供 embedding 給 GBDT |

**結論**：先跑 LightGBM 基線，若 CV 停滯再嘗試 LSTM/Transformer，或用 seq model 的 hidden state 作為新特徵餵給 GBDT（hybrid）。

> 參考：[XGBoost Beats LSTM and Transformers on Financial Time Series](https://dtsystems.dev/blog/xgboost-vs-lstm-financial-time-series)、[Comparing LightGBM, LSTM, and Transformer (Zenn)](https://zenn.dev/sigma_lab/articles/aitrader-series-model-comp-1-20260304?locale=en)、[Riiid! 4th Place Solution (arXiv 2102)](https://arxiv.org/pdf/2102.04250)

### 4.2 Tabular 特徵工程 — 重點

#### Lag 特徵
```python
# 在同一 rally 中，取前 N 拍的 actionId、pointId
for lag in [1, 2, 3]:
    df[f'action_lag{lag}'] = df.groupby('rally_id')['actionId'].shift(lag)
```

#### Transition 特徵（轉移矩陣）
- 計算 actionId_t → actionId_{t+1} 的轉移矩陣，取對數機率作為特徵。
- 計算 (action, point) 組合的聯合轉移機率。

#### Aggregation 特徵
- 同 rally 目前為止的 action 分布（histogram）、平均落點 x/y、回合長度。
- 跨 match 的球員歷史統計：個人 serve 得分率、特定球種頻率。

#### Position in Rally
- 拍號（第幾拍）+ 拍號的 log/sqrt 轉換（非線性）。
- 是否為發球拍（奇偶規則）。

> 參考：[Time Series Forecasting with LightGBM (Medium)](https://medium.com/@raniratnasri/time-series-forecasting-with-lightgbm-39c9e6c93f87)、[Time Series using LightGBM (GeeksforGeeks)](https://www.geeksforgeeks.org/machine-learning/time-series-using-lightgbm/)

### 4.3 多任務：共享表示 vs 分開建模

**分開建模**：
- 優點：各任務獨立調參、損失函數不衝突。
- 缺點：無法利用任務間相關性（如知道 actionId 有助於預測 pointId）。

**共享 encoder（MTL）**：
- 適用於神經網路架構：共用 LSTM/Transformer encoder，各任務接獨立 head。
- 任務損失加權：`total_loss = w1·loss_action + w2·loss_point + w3·loss_server`，w 對應競賽評分比例（0.4、0.4、0.2）。
- 文獻指出：當任務相關性高時，MTL 的共享 representation 顯著優於分開訓練。

**GBDT MTL 替代方案**：
- 串聯預測：先預測 actionId，將其預測值（或機率 top-K）作為特徵，再預測 pointId。
- 注意：若 test 時 actionId 未知，需用預測值（引入雜訊），不如直接用機率向量。

> 參考：[Multi-task learning - Wikipedia](https://en.wikipedia.org/wiki/Multi-task_learning)、[Meta Multi-Task Learning for Sequence Modeling (arXiv 1802)](https://arxiv.org/pdf/1802.08969)、[Multi-Task Learning for Sequence Tagging: An Empirical Study (arXiv 1808)](https://arxiv.org/pdf/1808.04151)

---

## 5. Ensembling / Stacking / Calibration

### 5.1 Probability-level Ensemble（排名最優先）

```python
# 簡單平均（多數情況已夠好）
ensemble_prob = (prob_model1 + prob_model2 + prob_model3) / 3

# Rank-average（對分布差異鬆散更穩健）
from scipy.stats import rankdata
ens = (rankdata(prob1) + rankdata(prob2)) / 2
```

- 多樣性 > 單模高分：錯誤不相關的模型組合效果最好。
- 不同模型家族（GBDT + NN）的 ensemble 通常優於同家族多個模型。
- 加權平均的權重用 OOF CV 分數優化（Nelder-Mead 或格點搜尋），不可用最終 val。

> 參考：[Using Ensembles in Kaggle Data Science Competitions (KDNuggets)](https://www.kdnuggets.com/2015/06/ensembles-kaggle-data-science-competition-p3.html)、[Diversity in Ensemble Learning 2025 (Shadecoder)](https://www.shadecoder.com/topics/diversity-in-ensemble-learning-a-comprehensive-guide-for-2025)

### 5.2 OOF Stacking

1. **Level-0（base models）**：K 種不同模型，各自 5-fold OOF，得到訓練集完整 OOF 預測矩陣（N_train × K）和 test 平均預測。
2. **Level-1（meta learner）**：以 OOF 矩陣為特徵訓練 meta model（通常是 LightGBM 或 Logistic Regression）。
3. **注意**：meta learner 的超參數也要在 OOF 上調，不能在 Level-0 的 val 集上調（雙重洩漏）。

```python
# 正確的 OOF stacking
meta_X_train = np.column_stack([oof_lgb, oof_xgb, oof_nn])
meta_X_test  = np.column_stack([test_lgb, test_xgb, test_nn])
meta_model.fit(meta_X_train, y_train)
```

> 參考：[TPS Oct 2021 Ensemble Stacking 101 w/ OOF (Kaggle)](https://www.kaggle.com/code/aayush26/tps-oct-2021-ensemble-stacking-101-w-oof/execution)、[vecstack: Python package for stacking (GitHub)](https://github.com/vecxoz/vecstack)、[Stacked Ensemble Models SAS 2017](https://support.sas.com/resources/papers/proceedings17/SAS0437-2017.pdf)

### 5.3 AUC 的機率校準

AUC 是排序指標，**校準不直接影響 AUC**，但校準後機率有助於：
1. ensemble 時各模型機率在同一尺度，平均更合理。
2. serverGetPoint 若需機率輸出給下游邏輯，校準後更可靠。

**推薦方法**：

| 方法 | 適用 | 特點 |
|------|------|------|
| Temperature Scaling | 神經網路 logit | 簡單，1 個參數，不改變 AUC |
| Platt Scaling | SVM / 任意分類器 | 邏輯斯回歸後處理，簡單 |
| Isotonic Regression | 任意，資料量需大 | 非參數，可能過擬合小資料 |
| Dirichlet Calibration | 多分類 | 優於 OvR 的多分類校準 |

Temperature scaling 在多分類設定下自然支持 softmax，優於 OvR 策略。AUC 提升主要來自更好的特徵/模型，非校準。

> 參考：[Probability Calibration — scikit-learn](https://scikit-learn.org/stable/modules/calibration.html)、[Beyond Temperature Scaling: Dirichlet Calibration (NeurIPS)](http://papers.neurips.cc/paper/9397-beyond-temperature-scaling-obtaining-well-calibrated-multi-class-probabilities-with-dirichlet-calibration.pdf)、[The Complete Guide to Platt Scaling](https://www.blog.trainindata.com/complete-guide-to-platt-scaling/)

---

## 6. Top-10 必試清單（依期望提分 / 風險排序）

| 排名 | 技巧 | 影響目標 | 為何有效 | 期望增益 | overfit 風險 | 備註 |
|------|------|---------|---------|----------|-------------|------|
| 1 | **GroupKFold (match 分組) + CV 截斷 prefix** | 全部 | 消除 group leakage，使 CV 可信，所有後續決策的基礎 | 間接，CV 可信度 ↑↑↑ | 極低 | 最優先，若 CV 不可信一切無效 |
| 2 | **Lag / transition 特徵工程（前 1-3 拍 action/point）** | actionId, pointId | 序列依賴性強，GBDT 無法自動學序列，需手工特徵 | +0.03–0.08 F1 | 低（OOF 驗證） | 與 position in rally 特徵一起做 |
| 3 | **class_weight='balanced' 或 logit adjustment** | actionId (稀有球種), pointId | macro-F1 對稀有類敏感，加權使稀有類被學習 | +0.02–0.05 macro-F1 | 低 | 先試 class_weight，再試 LDAM |
| 4 | **leaked serverGetPoint post-hoc override** | serverGetPoint AUC | 67% rally 直接覆蓋為真值，AUC 提升確定 | +0.02–0.04 整體 | 低（不改 model） | 僅做 post-hoc，不入訓練 |
| 5 | **OOF per-class threshold 後調（actionId + pointId）** | actionId, pointId | macro-F1 可被 argmax→threshold 後處理顯著提升 | +0.01–0.03 macro-F1 | 中（需嚴格在 OOF 上調） | 閾值 std 大則放棄 |
| 6 | **多模型 probability ensemble（GBDT + NN）** | 全部 | 不相關錯誤互補，ensemble 幾乎必勝 | +0.01–0.03 整體 | 低（機率平均） | Rank-average 對分布差異更穩健 |
| 7 | **adversarial validation 篩查分布差異** | 全部 | 找出 train/test 差異特徵，修正後 CV 更對齊 LB | 間接，LB 對齊 ↑ | 極低 | 先做再決定特徵集 |
| 8 | **Aggregation 特徵（球員歷史統計、rally 前段摘要）** | actionId, pointId | 球員個人風格是強先驗，跨 rally 統計提供穩定信號 | +0.01–0.03 F1 | 低 | 注意不洩漏未來 rally 資訊 |
| 9 | **Temperature Scaling 校準 + ensemble 機率對齊** | serverGetPoint AUC | 校準後不同模型機率在同尺度，ensemble 效果更好 | +0.005–0.01 | 低 | 在 OOF 上 fit T，test 上 apply |
| 10 | **pseudo-labeling（soft label 方式）對 non-leaked test rally** | serverGetPoint | 用預測機率（soft）擴充 train，可小幅提升模型信心 | +0.005–0.02 | 高（confirmation bias） | 只在前 9 項已完成後嘗試；監控 OOF 不下降 |

### 使用注意事項

- **排名 1 和 7（CV 基礎設施）必須最先做完**，一旦 CV 可信，其他所有技巧都可以用 CV delta 客觀衡量。
- **排名 2 和 8（特徵工程）可平行進行**，是本題最高性價比的提分來源。
- **排名 4（leak override）是確定性增益**，但不要浪費提交次數驗證——本地算一遍即可，留提交給真正的模型改善。
- **排名 10（pseudo-labeling）高風險**，僅作為最後手段；若 Private 的 leak 比例更低，pseudo-labeling 引入的偏差可能傷害最終排名。

---

## 參考文獻索引

### macro-F1 & 不平衡分類
- [The Ultimate F1 Score Guide for Imbalanced Classes](https://www.numberanalytics.com/blog/f1-score-imbalanced-classes-guide)
- [Optimal Thresholding of Classifiers to Maximize F1 Measure (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4442797/)
- [Threshold optimization for F measure of macro-averaged P&R (ScienceDirect)](https://www.sciencedirect.com/science/article/abs/pii/S003132032030056X)
- [A Gentle Introduction to Threshold-Moving (MachineLearningMastery)](https://machinelearningmastery.com/threshold-moving-for-imbalanced-classification/)
- [Improved Balanced Classification with Grounded Loss Functions (arXiv 2512.23947)](https://arxiv.org/pdf/2512.23947)
- [Focal Loss for Imbalanced Classification](https://www.abhik.ai/concepts/losses/focal-loss)
- [Adjusting Logit for Long-Tailed Visual Recognition (arXiv 2305)](https://arxiv.org/pdf/2305.10648)
- [Multi-class Classification with Focal Loss (DLology)](https://www.dlology.com/blog/multi-class-classification-with-focal-loss-for-imbalanced-datasets/)
- [CAMO: Class-Aware Minority-Optimized Ensemble (arXiv 2604.07583)](https://arxiv.org/pdf/2604.07583)
- [Multiclass threshold-based classification (arXiv 2505.11276)](https://arxiv.org/pdf/2505.11276)

### CV & 驗證設計
- [IEEE LGBM with GroupKFold CV (Kaggle)](https://www.kaggle.com/code/kyakovlev/ieee-lgbm-with-groupkfold-cv)
- [GroupKFold and Stratified GroupKFold EfficientNet (Kaggle)](https://www.kaggle.com/code/reighns/groupkfold-and-stratified-groupkfold-efficientnet)
- [Stratified Group K-Fold Guide (Insightful Data Lab)](https://insightful-data-lab.com/2025/08/24/stratified-group-k-fold/)
- [What is Adversarial Validation (Kaggle Notebook)](https://www.kaggle.com/code/carlmcbrideellis/what-is-adversarial-validation)
- [IGNV Adversarial Validation CV/LB Differences (Kaggle)](https://www.kaggle.com/code/ajcostarino/ignv-adversarial-validation-cv-lb-differences/data)
- [Adversarial Validation in Geospatial ML (arXiv 2404.12575)](https://arxiv.org/pdf/2404.12575)
- [Adversarial Validation Improving Ranking in Hackathon (Analytics Vidhya)](https://www.analyticsvidhya.com/blog/2023/02/adversarial-validation-improving-ranking-in-hackathon/)
- [IEEE CV Options with Gap (Kaggle)](https://www.kaggle.com/kyakovlev/ieee-cv-options-with-gap)

### Public LB overfitting & 洩漏
- [Kaggle Handbook: Survive a Shake-up (Medium)](https://medium.com/global-maksimum-data-information-technologies/kaggle-handbook-fundamentals-to-survive-a-kaggle-shake-up-3dec0c085bc8)
- [Kaggle Handbook Tips & Tricks (Medium)](https://medium.com/global-maksimum-data-information-technologies/kaggle-handbook-tips-tricks-to-survive-a-kaggle-shake-up-23675beed05e)
- [Overfitting the Leaderboard (Kaggle)](https://www.kaggle.com/code/caseyftw/overfitting-the-leaderboard)
- [Model Selection Tips from Competitive ML (MachineLearningMastery)](https://machinelearningmastery.com/model-selection-tips-from-competitive-machine-learning/)
- [Climbing the Kaggle Leaderboard by Exploiting the Log-Loss Oracle (arXiv 1707.01825)](https://arxiv.org/pdf/1707.01825)
- [Understanding and Preventing Data Leakage in ML (Kaggle)](https://www.kaggle.com/general/513005)

### 序列建模 & 特徵工程
- [XGBoost Beats LSTM and Transformers on Financial Time Series (D&T Systems)](https://dtsystems.dev/blog/xgboost-vs-lstm-financial-time-series)
- [Comparing LightGBM, LSTM, and Transformer (Zenn)](https://zenn.dev/sigma_lab/articles/aitrader-series-model-comp-1-20260304?locale=en)
- [Riiid! Answer Correctness Prediction 4th Place Solution (arXiv 2102.04250)](https://arxiv.org/pdf/2102.04250)
- [Time Series Forecasting with LightGBM (Medium)](https://medium.com/@raniratnasri/time-series-forecasting-with-lightgbm-39c9e6c93f87)
- [Time Series using LightGBM (GeeksforGeeks)](https://www.geeksforgeeks.org/machine-learning/time-series-using-lightgbm/)
- [Multi-task learning Wikipedia](https://en.wikipedia.org/wiki/Multi-task_learning)
- [Meta Multi-Task Learning for Sequence Modeling (arXiv 1802.08969)](https://arxiv.org/pdf/1802.08969)
- [Multi-Task Learning for Sequence Tagging (arXiv 1808.04151)](https://arxiv.org/pdf/1808.04151)

### Ensembling & Calibration
- [Using Ensembles in Kaggle Competitions Part 3 (KDNuggets)](https://www.kdnuggets.com/2015/06/ensembles-kaggle-data-science-competition-p3.html)
- [TPS Oct 2021 Ensemble Stacking 101 w/ OOF (Kaggle)](https://www.kaggle.com/code/aayush26/tps-oct-2021-ensemble-stacking-101-w-oof/execution)
- [vecstack: Python package for stacking (GitHub)](https://github.com/vecxoz/vecstack)
- [Diversity in Ensemble Learning 2025 (Shadecoder)](https://www.shadecoder.com/topics/diversity-in-ensemble-learning-a-comprehensive-guide-for-2025)
- [Probability Calibration — scikit-learn](https://scikit-learn.org/stable/modules/calibration.html)
- [Beyond Temperature Scaling: Dirichlet Calibration (NeurIPS)](http://papers.neurips.cc/paper/9397-beyond-temperature-scaling-obtaining-well-calibrated-multi-class-probabilities-with-dirichlet-calibration.pdf)
- [The Complete Guide to Platt Scaling (Train in Data)](https://www.blog.trainindata.com/complete-guide-to-platt-scaling/)
- [The Kaggle Grandmasters Playbook: 7 Battle-Tested Techniques (NVIDIA)](https://developer.nvidia.com/blog/the-kaggle-grandmasters-playbook-7-battle-tested-modeling-techniques-for-tabular-data/)
