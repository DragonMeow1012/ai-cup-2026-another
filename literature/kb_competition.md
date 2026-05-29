# 2026 AI CUP 桌球逐拍預測 — 競賽知識庫

> **最後更新**：2026-05-30
> **任務**：給定 rally 前 n−1 拍的類別特徵序列，預測第 n 拍 actionId（19 類）、pointId（10 類），以及整回合 serverGetPoint（二分類）。
> **評分**：`Final = 0.4 × macro-F1(action) + 0.4 × macro-F1(point) + 0.2 × AUC(server)`
> **關鍵結構特徵**：test 中位數只提供 2 拍（cold-start prefix），train/test 來自完全不同的 match（球員互斥），所有特徵均為類別型，無影像/座標。

---

## 目錄

1. [同類競賽與學術論文](#section1)
   - 1.1 羽球 CoachAI / ShuttleNet 生態
   - 1.2 桌球 stroke 分析
   - 1.3 其他球類「下一事件預測」
   - 1.4 多任務學習與評分優化
2. [頂尖解法做法（排行榜分析）](#section2)
   - 2.1 同場競賽公開 repo 分析
   - 2.2 序列模型 vs GBDT tabular
   - 2.3 特徵工程方向
   - 2.4 Ensemble 與後處理
   - 2.5 Cross-validation 設計
3. [AI CUP / AIdea 平台特性](#section3)
4. [針對本題的可操作建議（依槓桿排序）](#section4)

---

<a name="section1"></a>
## 1. 同類競賽與學術論文

### 1.1 羽球 CoachAI / ShuttleNet 生態

#### ShuttleNet（AAAI 2022）

ShuttleNet 是最直接與本任務同型態的「next-stroke forecasting」學術 baseline。架構核心為：
- **Transformer-based Rally Extractor (TRE)**：編碼整個 rally 進度上下文。
- **Transformer-based Player Extractor (TPE)**：以 mask 分離 server 與 receiver 的打法習慣。
- **Position-aware Gated Fusion Network (PGFN)**：根據 sequence 位置動態加權兩條 context。
- **雙 output head**：shot type（分類）+ landing area（回歸或分類）。

評估顯示 ShuttleNet 在 cross-entropy 上顯著優於 LSTM/Markov baseline，並在 CoachAI 2023 作為官方 baseline。GitHub 官方倉庫：[wywyWang/CoachAI-Projects](https://github.com/wywyWang/CoachAI-Projects)（MIT License，245★）。論文：[arXiv:2112.01044](https://arxiv.org/abs/2112.01044)

#### ShuttleSet22 / CoachAI Badminton Challenge 2023

ShuttleSet22 是 2022 年高規格羽球資料集，收錄 35 位球員、58 場比賽、2,888 rallies、30,172 拍，含 shot type、落點、球員角色標注。CoachAI Badminton Challenge 2023 在 IJCAI 2023 舉辦，Track 2 要求根據前 4 拍預測下一拍的 shot type 與落點；約 100 隊報名、16 隊提交最終結果。評估指標：shot-type 用 cross-entropy，area coordinate 用 MAE。[arXiv:2306.15664](https://arxiv.org/abs/2306.15664)

**本任務對應性**：ShuttleSet22 的「前 4 拍 → 下一拍」設計與本題「前 n−1 拍 → 下一拍」高度對應，但本題 prefix 更短（中位數 2 拍），且評分改用 macro-F1 + AUC，對長尾類別更敏感。

#### CoachAI 2023 競賽前三解法

| 隊伍 | 名次 | 核心方法 | 論文 |
|------|------|----------|------|
| Intro_to_AI_team8 | 1st (shot type) | Advanced ShuttleNet + 加權歷史 context | [arXiv:2307.13715](https://arxiv.org/abs/2307.13715) |
| Badminseok（MuLMINet） | 2nd overall | Multi-Layer Multi-Input Transformer + 加權 loss，擴充輸入至 8 特徵 | [arXiv:2307.08262](https://arxiv.org/abs/2307.08262) |
| NTNUEE AIoTLab | Golden (Track 1 video) | YOLOv7 + X3D + EfficientNet + Transformer pipeline，0.78/1.0 score | [ar5iv:2308.12645](https://ar5iv.labs.arxiv.org/html/2308.12645) |

**MuLMINet 關鍵創新**：
1. 輸入擴充：用 Cramér's V 做特徵相關性分析，加入 landing height（相關 0.68）、backhand（0.25）、around-head（0.23）等輔助特徵。
2. Weighted loss：`L_total = α·L_primary + (1−α)·L_auxiliary`，最佳 α=0.3~0.45。
3. GitHub：[stan5dard/IJCAI-CoachAI-Challenge-2023](https://github.com/stan5dard/IJCAI-CoachAI-Challenge-2023)

**核心 insight（直接可移植）**：11 隊中只有 area coordinate 超過 ShuttleNet 的寥寥幾隊，shot type 改善幅度更大（CE：2.18→1.79）；多任務聯合訓練對 shot type 比 area 更有效。[[ShuttleSet22 Benchmark](https://arxiv.org/html/2306.15664)]

#### DyMF：Dynamic Graphs and Hierarchical Fusion（AAAI 2023）

DyMF 用 **Player Movements graph** 動態建模雙方策略互動，透過 hierarchical fusion 同時預測下一拍 shot type 與球員移動位置，在 shot type 指標上超越 ShuttleNet。論文：[arXiv:2211.12217](https://arxiv.org/abs/2211.12217)；AAAI'23 官方：[proceedings](https://ojs.aaai.org/index.php/AAAI/article/view/25855)

#### RallyTemPose（CVPR 2024 Workshop）

Transformer encoder-decoder 結合球員 skeleton pose、court position、player embedding 預測下一拍。關鍵創新：**從預訓練 LLM 抽取的 stroke text description embedding**（stroke semantic prior）作為附加輸入，顯著提升預測準確率。[[CVPR OpenAccess](https://openaccess.thecvf.com/content/CVPR2024W/CVsports/html/Ibh_A_Stroke_of_Genius_Predicting_the_Next_Move_in_Badminton_CVPRW_2024_paper.html)]

#### BADGE：LLM-based Badminton Report Generation（IJCAI 2024 Workshop）

GPT-4 + ShuttleSet 資料，用 CSV 格式 + Chain-of-Thought prompting 自動生成羽球賽事報告與評估。結論：GPT-4 on CSV + CoT 表現最佳。**與 next-stroke 預測無直接關係，但說明 LLM 可消化 rally 序列。** [arXiv:2406.18116](https://arxiv.org/abs/2406.18116)；GitHub：[AndyChiangSH/BADGE](https://github.com/AndyChiangSH/BADGE)

---

### 1.2 桌球 stroke 分析

#### LSTM-BPNN + SHAP（Scientific Reports 2023）

分析 100 場世界頂尖男單賽（8,535 rallies，2019–2022），用 LSTM（50 nodes）+ BPNN（40 nodes）混合模型回歸每局勝率，R²=0.988。**SHAP 分析發現 end-phase 的 serve-attack 與 receive-attack 對勝負影響最大**，mid/early phase 重要性遠低於 end phase。這對本任務的啟發：rally 末段特徵（最後幾拍的 action/point/strength）對 serverGetPoint 預測有高信號，應在 LGBM feature engineering 中加強。[PMC10352295](https://pmc.ncbi.nlm.nih.gov/articles/PMC10352295/)

#### 桌球下一拍預測（MJSSM 2026）

使用雙 encoder-decoder Transformer 預測桌球 stroke type（top-1：57.2%）與 landing zone（top-1：42.8%），top-5 準確率分別達 98.2% 與 91.8%。架構以 rally 序列 + 個別球員 context 為雙流，attention 機制評估球技相對重要性，並整合球速與旋轉作為額外輸入。[mjssm.me 2026](https://www.mjssm.me/clanci/MJSSM_March_2026_Wu.pdf)

#### Extended OpenTT Games Dataset（arXiv 2025）

OpenTTGames 的擴充標注版，12 支影片、1,457 拍、282 次 rally 結尾事件，標注含 stroke 類型（forehand/backhand/serve/loop/smash 等）、posture、landing side，以及 point outcome（6 類：out/net/winner/miss 等）。可作為 cross-domain validation 資源。[arXiv:2512.19327](https://arxiv.org/abs/2512.19327)

#### AI CUP 2025 春季賽：桌球智慧球拍資料精準分析

AI CUP 2025 的相近任務：從 6-axis IMU 感測器資料預測球員性別、慣用手、球齡、等級，評分用 ROC AUC，每日最多提交 3 次。Public LB 先行，Private LB 為最終排名依據。30 名解法（Top 3%）關鍵要素：StratifiedGroupKFold by player ID、652 個原始特徵 → PCA 70 維、LGBM+XGBoost+CatBoost+RF 四模型 ensemble。[[GitHub: yuchen0515/AI_CUP_2025_Table_Tennis](https://github.com/yuchen0515/AI_CUP_2025_Table_Tennis)]；[[T-Brain 競賽頁](https://tbrain.trendmicro.com.tw/Competitions/Details/39)]

---

### 1.3 其他球類「下一事件預測」

#### A Foundation Model for Soccer（arXiv:2407.14558）

Transformer decoder 對足球動作序列做 next-token pretraining，學到有意義的 action embedding 與 player embedding，可遷移到下游 player valuation 任務。**直接可移植：把本任務所有 rallies 拼接成 mega-sequence，做 decoder LM 預訓練。**

#### Modeling Matches as Language / ScoutGPT（arXiv:2603.15212）

NanoGPT-style 把足球賽事當語言，next-token prediction 預訓練，學到球員 style representation。可供本任務 decoder-only 預訓練使用。

#### SportsNGEN：Sustained Generation of Multi-player Sports Gameplay（arXiv:2403.12977）

Tennis rally 的 decoder Transformer，訓練方式為 next-stroke 預測；提供推理策略：beam search over shot type × landing area joint space。

#### SPADE-LSTM：Badminton Next-Stroke Prediction

SPADE（序列模式挖掘）結合 LSTM，對 10 類羽球球種做下一拍預測，是 ShuttleNet 前的標準 baseline。[[IJADIS Journal](https://ijadis.org/index.php/ijadis/article/view/1510)]

#### KNN-HMM Real-time Stroke Prediction（Springer 2026）

K-Nearest Neighbours + Hidden Markov Model 組合，用於羽球即時球種預測。強調序列的 time-dependent characteristics。[[Springer Nature Link](https://link.springer.com/article/10.1186/s40537-026-01396-7)]

---

### 1.4 多任務學習與評分優化

#### Multi-task Loss Weighting

- **Uncertainty Weighting**（Kendall et al. CVPR 2018）：為每個任務學習 log σ_i，自動平衡 action/point/server 三個 loss。[arXiv:1705.07115](https://arxiv.org/abs/1705.07115)
- **PCGrad**（Yu et al. NeurIPS 2020）：梯度衝突投影，避免三任務互相干擾。[arXiv:2001.06782](https://arxiv.org/abs/2001.06782)
- **Nash-MTL**（Navon et al. ICML 2022）：Nash bargaining 框架，對 loss scale 不同的任務有效。[arXiv:2202.01017](https://arxiv.org/abs/2202.01017)

#### 長尾分類（macro-F1 直接相關）

- **Logit Adjustment**（Menon ICLR 2021）：訓練時對 logits 加 log(p_y)，Bayes-consistent。[arXiv:2007.07314](https://arxiv.org/abs/2007.07314)
- **LDAM-DRW**（Cao NeurIPS 2019）：少數類更大 margin + delayed re-weighting 排程。[arXiv:1906.07413](https://arxiv.org/abs/1906.07413)
- **PolyLoss**（Leng ICLR 2022）：只多 1 行 code + 1 個超參，通常帶來 +0.5~1% F1。[arXiv:2204.12511](https://arxiv.org/abs/2204.12511)

#### Threshold Tuning for macro-F1

Lipton et al.（2014）數學推導：macro-F1 最大化等價於對每個類別選擇獨立 threshold。plug-in estimator：對 OOF 機率做 coordinate descent，每個類別 sweep 31 個 bias 值，60 輪收斂。[arXiv:1402.1892](https://arxiv.org/abs/1402.1892)。本任務 exp08 已實作此方法，F1_point 提升約 +0.02。

---

<a name="section2"></a>
## 2. 頂尖解法做法

### 2.1 同場競賽公開 repo 分析

以下三個倉庫均指向**同一場 2026 AI CUP 桌球逐拍預測競賽**（14,995 rallies 訓練集，1,236~1,845 rallies 測試集，欄位完全一致）：

#### LazOof69/pingpong（同場競賽，最完整）

- Public LB = **0.3578**（Low 但最誠實）
- 架構：BiLSTM（hidden=192, 2 layers）+ multi-head attention pooling（4 heads）+ LightGBM 49 特徵 ensemble。
- Point head 拼接 action softmax 形成 cascade（action → point 強迫依賴）。
- 手工 feature 包含：context length / deuce-game-point pressure / lag action bigrams / attack-control-defense counts。
- **記錄了 22 種 failure pattern**（Transformer 70k 樣本不足、Focal+class weights double suppression、serverGetPoint 作為 input feature 導致洩漏等）。
- **關鍵 insight**：train 平均 5.65 拍 vs test 平均 2.90 拍（56% test rally ≤ 2 拍），是結構性 distribution shift 的根因；OOF 評估需 length-weighted 才貼近 LB。
- [[GitHub](https://github.com/LazOof69/pingpong)]

#### Claraa1110/table-tennis-rally-prediction（同場競賽，最新 Transformer 版）

- 架構：RallyTransformer（4 層, 8 heads, d=192, max_seq=24）+ cross-attention（self vs opponent）+ task-specific query token。
- GBDT cascade：LightGBM 3000 rounds（leaves=95）+ CatBoost 2000 rounds（depth=7）→ action → point → server cascade。
- 訓練：AdamW lr=5e-4, Focal Loss γ=2.0, Mixup α=0.2, EMA decay=0.999, label smoothing=0.05。
- Loss 權重嚴格對齊評分：`0.4·focal_CE(action) + 0.4·focal_CE(point) + 0.2·focal_BCE(server)`。
- **關鍵 insight**：player ID embedding（gamePlayerId, gamePlayerOtherId）是本競賽其他 baseline 遺漏的關鍵特徵；cross-attention 建模雙方互動。
- [[GitHub](https://github.com/Claraa1110/table-tennis-rally-prediction)]

#### lqi234488/AICUP-2026-Table-Tennis-Prediction（同場競賽，TF baseline）

- 雙層 LSTM + 3 個獨立 output head（softmax × 2 + sigmoid），sliding window MAX_LEN=10。
- 可作為獨立 sanity check，TF 版 vs PyTorch 版的 baseline 差異若過大代表實作問題。
- [[GitHub](https://github.com/lqi234488/AICUP-2026-Table-Tennis-Prediction)]

---

### 2.2 序列模型 vs GBDT Tabular

根據本競賽 LazOof69/pingpong 的 22 種 failure pattern 紀錄以及 ShuttleSet22 benchmark：

| 方法 | 本競賽適用性 | 原因 |
|------|------------|------|
| Causal Transformer（4L/6H/d192）| **可行，但需小心 overfit** | 84k stroke / 15k rally，中等規模；當前 exp08 主力。 |
| BiLSTM | **注意方向洩漏** | 預測「下一拍」必須是 unidirectional；exp03 BiLSTM 因 bidir 漏接未來 token 造成 F1a=0。 |
| GRU / deep Transformer（>4L）| **LazOof 報告 underperform** | 70k stroke 樣本對大型序列模型不足，會 overfit。 |
| LightGBM（tabular features）| **必加**，互補性高 | 49 手工特徵 val F1a=0.4337，單獨 AUC=0.8842；AUC 比 TX（0.99）差但提供多樣性。 |
| CatBoost | **推薦用於 AUC 任務** | 原生 categorical 支援，task3（binary serverGetPoint）效果突出。[[arXiv:1706.09516](https://arxiv.org/abs/1706.09516)] |
| xLSTM / Mamba | **試驗中** | 短序列（3~6 拍）可能優於標準 Transformer；[arXiv:2405.04517](https://arxiv.org/abs/2405.04517)，[arXiv:2312.00752](https://arxiv.org/abs/2312.00752) |
| TabPFN-v2 | **可試**（<10K rallies 甜蜜點）| in-context learning tabular，對 15K rallies 接近甜蜜點上限。[[arXiv:2502.17361](https://arxiv.org/abs/2502.17361)] |

**結論**：最佳策略是「序列模型（多 seed）+ GBDT tabular」probability-level ensemble，這也是本計畫 exp08 的做法（Final=0.4976）。

---

### 2.3 特徵工程方向

根據同場競賽 repo 分析、SHAP 分析（桌球 Scientific Reports 2023）、ShuttleSet22 benchmark，高槓桿特徵方向：

**序列特徵（per-rally tabular）**

| 特徵類別 | 具體欄位 | 信號強度 |
|---------|--------|---------|
| Rally 長度 | known_len, log_known_len, is_serve_only（known_len=1）| 高 |
| 壓力局面 | is_deuce, is_game_point, score_diff_last, score_sum_last | 高（SHAP end-phase insight）|
| 末拍屬性 | actionId/pointId/spinId/strengthId/handId_last（最後一拍）| 高 |
| Lag 特徵 | actionId_lag1/2/3, pointId_lag1/2/3 | 高 |
| Bigram 交互 | actionId×actionId_prev, pointId×pointId_prev | 中 |
| 球員 ID | player_self_last, player_other_last, next_striker | 中（Claraa 版獨有）|
| 直方圖計數 | cnt_a{0..18}（各 action 出現次數）| 中 |
| Rally 統計 | mean_strength, mean_spin, distinct_actions | 低~中 |

**不能用的特徵（洩漏）**

- `serverGetPoint` 直接作為輸入特徵（LazOof 列為 #1 failure；exp01 親自驗證 AUC→0.006）。
- train 每 rally 末位的 end-marker 行（pointId=0 佔 99.99%）必須在訓練時丟掉（`drop_end_marker=True`）。
- actionId=15~18（發球種類）不可能出現於 next-stroke target，必須 zero-mask。

---

### 2.4 Ensemble 與後處理

#### Probability-level Ensemble（vs Weight Soup）

- **Weight soup**（Wortsman ICML 2022 [arXiv:2203.05482](https://arxiv.org/abs/2203.05482)）在本任務失敗：不同 seed 的模型落在不同 loss basin，uniform weight average 使 F1a 從 0.5 跌到 0.36（exp06 multi-seed weight soup）。
- **正確做法**：在機率層面做加權平均（per-head weight），而非參數層面。exp08 uniform 等權（action/point 各 1/4，rally 1/3 不含 LGBM）取得最佳效果。

#### Post-hoc Macro-F1 Threshold Tuning

- 對 blended val 機率做 **per-class log-bias coordinate ascent**：`argmax(log p_c + bias_c)`。
- 60 輪 coordinate descent，每個類別掃 31 個 bias 值。
- 效果：F1_point +0.02（LazOof 報告 F1_point +0.0186, F1_action +0.0086）。

#### EDA-driven 規則 Masking

- `known_len == 1`（接發拍）：actionId 候選只有 {1,3,4,6,7,8,9,10,11,12}，其他 zero-mask 並 renormalise。
- `actionId == 0`：在 next-stroke 任務中永遠不出現，強制 -30 mask。

#### SWA（Stochastic Weight Averaging）

- Izmailov 等人（UAI 2018 [arXiv:1803.05407](https://arxiv.org/abs/1803.05407)）：訓練後段 epoch 的參數平均，提升泛化性。建議加在 epoch 70% 之後。

---

### 2.5 Cross-validation 設計

**核心問題**：train/test 來自不同 match（球員互斥），random split 會導致 val 與實際 test 的 distribution gap 被低估。

**正確 CV 策略**（引自 scikit-learn 文件 [sklearn.model_selection.LeaveOneGroupOut](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.LeaveOneGroupOut.html)）：

| 策略 | 適用情境 | 本題推薦度 |
|------|---------|----------|
| StratifiedKFold by serverGetPoint | 快速 sanity check | 目前 exp08 用，較 optimistic |
| GroupKFold by match_id | 嚴格的 match-level split | **推薦**，模擬 train/test 互斥 |
| LeaveOneMatchOut | 最保守，N_match fold | 計算量大但最準確 |
| StratifiedGroupKFold by (player, label) | 兼顧 class balance 與 group | **推薦**（AI CUP 2025 Top3% 方案用此法）|

**Length-weighted OOF 評估**：由於 train 平均 5.65 拍 vs test 平均 3.07 拍，OOF 必須只對 `last position`（known_len−1 位置的預測）計算 macro-F1，或做 length-weighted sampling，才能貼近 LB。

---

<a name="section3"></a>
## 3. AI CUP / AIdea 平台特性

### 3.1 平台基本規則

AI CUP 是台灣教育部全國大專校院人工智慧競賽，由 T-Brain（Trend Micro）或 AIdea 平台主辦，每年春秋兩季。關鍵規則：

- **每日提交上限：3 次**（Public dataset + Private dataset 合計）[[T-Brain 競賽頁](https://tbrain.trendmicro.com.tw/Competitions/Details/39)]
- **Public Leaderboard**：即時顯示，用部分測試資料（約 40~50%）計算。
- **Private Leaderboard**：競賽結束後公布，用全部剩餘測試資料計算（約 50~60%），是最終排名依據。
- 頒獎條件：需提交技術報告 + 程式碼，主辦方以 LB 排名 + 報告品質雙重評審。

### 3.2 Public-Private Shake-up 風險

「Shake-up」指 Public LB 排名與 Private LB 排名的落差，是 competition ML 的常見風險：

> "If you overfit the test set you can do very well in the public leaderboard and very bad in the private one." [[DataCamp](https://campus.datacamp.com/courses/winning-a-kaggle-competition-in-python/kaggle-competitions-process)]

**本題特殊風險**：

1. **train-test 結構洩漏（exp12 親自驗證）**：若用 val 末位行（含 serverGetPoint end-marker）訓練，val AUC 會虛高（0.9974 降至 0.0064 的反向錯誤）。這類 bug 在 Public LB 可能不明顯，但 Private LB 會崩潰。
2. **Short-prefix test distribution**：LB 用 test rally 的 known_len 分布評分，OOF val 必須模擬相同分布（last-only 評估），否則 val 分數比 LB 樂觀 0.05~0.10。
3. **每日 3 次上限**：強烈建議在提交前先做 LB-honest local evaluation，避免浪費提交機會在「已知失敗」的版本上。

### 3.3 同場競賽觀察

由已知公開 repo（LazOof69/pingpong、Claraa1110）及本計畫 exp 系列的比較：

| 方法 | Public LB | Val (honest) | 備註 |
|------|-----------|-------------|------|
| 官方 baseline LSTM（推估）| ~0.30 | ~0.29 | 含洩漏 bug |
| LazOof BiLSTM+LGBM ensemble | 0.3578 | 0.4816 OOF | LB 比 val 低，short-prefix gap |
| 本計畫 exp08 TX×3+LGBM | ~0.50 | **0.4976** | third place 線 0.5001 |

**現象**：val（LB-honest）分數約 0.5 對應 Public LB 約 0.35~0.40，gap 主要來自 test 短 prefix 的分布差異。**LazOof 是目前公開倉庫中分析最透徹的，其 `TEST_DISTRIBUTION_ANALYSIS.md` 記錄了完整的 val→LB gap 計算。**

---

<a name="section4"></a>
## 4. 針對本題的可操作建議（依槓桿排序）

以下 10 條建議，每條標明影響的評分分量，由高槓桿到低槓桿排序。均基於上述文獻、競賽公開 repo 及本計畫 exp01~exp12 的實驗結果。

---

### Takeaway 1：修正所有結構性洩漏（槓桿：全局，不修正一切白費）

**影響**：0.4·F1_action + 0.4·F1_point + 0.2·AUC 全部。

本計畫 exp01 → exp02 的 AUC 從 0.0064 到 0.9948（+98%）即來自此修正。

必做三件事：
1. `drop_end_marker=True`：丟棄每個 rally 的末位行（end-marker，pointId=0 佔 99.99%）。
2. `unused_action_idx=[15,16,17,18]`：發球類別在 next-stroke 中不可能出現，logit 設為 −30（不能 −inf，否則 label smoothing 的 mean-log-softmax 爆 +inf）。
3. 禁止使用 `serverGetPoint` 作為序列輸入特徵（即使 train 內 99.88% 可推導，test 沒有 end-marker 此規則即失效）。

---

### Takeaway 2：Post-hoc Macro-F1 Threshold Tuning（槓桿：+0.01~0.03 F1）

**影響**：0.4·F1_action + 0.4·F1_point。

對所有模型的 blended OOF 機率做 **per-class log-bias coordinate ascent**：
```
argmax_c [ log p_c + bias_c ]
```
60 輪 × 31 grid values per class。只需 val OOF 機率，不需重訓。

本計畫 exp08 已實作；LazOof 報告 F1_action +0.0086、F1_point +0.0186。理論依據：[Lipton et al. arXiv:1402.1892](https://arxiv.org/abs/1402.1892)。

---

### Takeaway 3：EDA-driven 規則 Mask（槓桿：+0.005~0.01 F1_action）

**影響**：0.4·F1_action。

```python
# known_len=1 時（接發拍，佔 test 27.5%）
valid_actions_k1 = {1,3,4,6,7,8,9,10,11,12}
# 其他 action class 不可能出現，zero-mask 並 renormalise
```

此規則來自 EDA（本計畫），無需任何模型訓練，幾乎 free lunch。

---

### Takeaway 4：Player ID Embedding（槓桿：+0.01~0.02 F1）

**影響**：0.4·F1_action + 0.4·F1_point。

Claraa1110 repo 使用 `gamePlayerId` 與 `gamePlayerOtherId` 的 learned embedding（d=48），作為 per-token 附加特徵。ShuttleNet（[arXiv:2112.01044](https://arxiv.org/abs/2112.01044)）的 Player Extractor 亦以此建模個人打法風格。

本計畫 exp08 架構中 player embed 使用 d=48，但 LazOof 指出 per-player feature 在尾類球種稀疏時可能帶負向，建議加 dropout=0.3。

---

### Takeaway 5：Cross-attention（Self vs Opponent）+ Cascade Decoding（槓桿：+0.01~0.02 F1_point）

**影響**：0.4·F1_point（間接也影響 F1_action）。

Claraa1110 用 **task-specific query token + cross-attention** 在 action/point/server 三個 head 之間建立依賴；point head 的 input 拼接 action softmax。這對應球場邏輯：**知道下一拍球種後，落點的條件分布縮窄**（例如殺球不會落在近網 pointId=8/9/10）。

MuLMINet（[arXiv:2307.08262](https://arxiv.org/abs/2307.08262)）的 Cramér's V 分析顯示 landing height 與 shot type 相關係數達 0.68，直接驗證此依賴。

實作建議：point head 的 logits = `Linear(concat([h_t, action_softmax_t]))` 而非直接 `Linear(h_t)`。

---

### Takeaway 6：GroupKFold by Match（槓桿：val 校準度 +0.05~0.10）

**影響**：val 評估的可信度（間接影響所有決策）。

當前 exp08 用 stratified random split（seed=42，10% val），val Final=0.4976。但 train/test 球員互斥，更嚴格的 CV 應以 `match_id` 或 `player_id` 為 group：

```python
from sklearn.model_selection import GroupKFold
gkf = GroupKFold(n_splits=5)
for train_idx, val_idx in gkf.split(X, y, groups=match_ids):
    ...
```

AI CUP 2025 Top3% 方案使用 StratifiedGroupKFold by player ID，使 Public/Private LB 分數更穩定。[[GitHub: yuchen0515/AI_CUP_2025_Table_Tennis](https://github.com/yuchen0515/AI_CUP_2025_Table_Tennis)]

---

### Takeaway 7：Prefix-length Augmentation（針對 Train/Test Distribution Shift）（槓桿：+0.005~0.015）

**影響**：0.4·F1_action + 0.4·F1_point（短 prefix 位置的泛化）。

Train 平均 5.65 拍 vs Test 平均 3.07 拍，56% test rally ≤ 2 拍。訓練時若只對 last position 計算 loss，短 prefix 下的預測能力不足。

建議：訓練時對每個 rally 隨機截斷到 [1, T_eff−1] 的前綴長度，模擬 test 的 short prefix。exp07 嘗試了 p=0.5 的截斷 augmentation，結果 −0.007（不顯著），但更激進的排程（前期全長、後期強制截斷）有待驗證。

---

### Takeaway 8：Long-tail Loss（Logit Adjustment + PolyLoss）（槓桿：+0.01~0.02 F1_action）

**影響**：0.4·F1_action（19 類極長尾，尾類樣本<0.1%）。

本計畫使用 `inv_freq` 類別加權 CE，但未嘗試理論最優的 Logit Adjustment：
```python
# 訓練時 logit 加 log(p_y)，y 為真實類別
loss = CE(logits + log_priors[targets], targets)
```
[Menon et al. ICLR 2021, arXiv:2007.07314](https://arxiv.org/abs/2007.07314)

PolyLoss（[arXiv:2204.12511](https://arxiv.org/abs/2204.12511)）只需在 CE loss 上加一項 `ε·(1−p_t)`，通常帶來 +0.5~1% F1，實作成本極低。exp04 嘗試了 LA-loss 但效果持平（F1a −1.84%），可能要結合 DRW 兩階段 schedule 才有效。

---

### Takeaway 9：CatBoost 用於 serverGetPoint（槓桿：AUC 主要貢獻）

**影響**：0.2·AUC。

當前 TX Transformer 的 AUC=0.9974，LGBM 單獨 AUC=0.8842，因此 ensemble 的 rally 頭不含 LGBM（exp08 `w_rally=[1/3,1/3,1/3,0]`）。

進一步提升 AUC 的方向：
1. **CatBoost**：原生 categorical，對 binary AUC 有優勢，建議 depth=6, iterations=500, learning_rate=0.05。[[arXiv:1706.09516](https://arxiv.org/abs/1706.09516)]
2. **Rally-level aggregate features**：mean/std of action type, score trajectory curvature, serve-attack phase ratio（參考 Scientific Reports 2023 SHAP insight）。
3. **DAM Loss（Deep AUC Maximization）**：直接在 AUC 上做 gradient descent，比 BCE 更直接。[arXiv:2012.03173](https://arxiv.org/abs/2012.03173)

---

### Takeaway 10：Decoder-only 預訓練（Match-as-Language）（槓桿：+0.01~0.03，中高風險）

**影響**：0.4·F1_action + 0.4·F1_point（representation quality）。

把所有 train rallies 拼成 mega-token-sequence，用 decoder-only LM 做 next-token prediction 預訓練（類似 [ScoutGPT, arXiv:2603.15212](https://arxiv.org/abs/2603.15212)）：
```
[BOS] a1 p1 s1 a2 p2 s2 ... [SEP] a1 p1 s1 ...（下一個 rally）
```
預訓練後再 fine-tune 三頭。優點：能學到全局的 action/point transition matrix，對尾類有強先驗。缺點：本任務資料量不大（84k stroke），預訓練增益不確定，需 ablation 驗證。

---

## 參考來源彙整

| 主題 | 來源 |
|------|------|
| ShuttleNet AAAI 2022 | [arXiv:2112.01044](https://arxiv.org/abs/2112.01044) · [GitHub](https://github.com/wywyWang/CoachAI-Projects) |
| ShuttleSet22 IJCAI 2024 | [arXiv:2306.15664](https://arxiv.org/abs/2306.15664) |
| DyMF AAAI 2023 | [arXiv:2211.12217](https://arxiv.org/abs/2211.12217) · [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/25855) |
| MuLMINet CoachAI 2023 | [arXiv:2307.08262](https://arxiv.org/abs/2307.08262) · [GitHub](https://github.com/stan5dard/IJCAI-CoachAI-Challenge-2023) |
| Advanced ShuttleNet CoachAI 1st | [arXiv:2307.13715](https://arxiv.org/abs/2307.13715) |
| RallyTemPose CVPR 2024 | [CVPR OpenAccess](https://openaccess.thecvf.com/content/CVPR2024W/CVsports/html/Ibh_A_Stroke_of_Genius_Predicting_the_Next_Move_in_Badminton_CVPRW_2024_paper.html) |
| BADGE IJCAI 2024 | [arXiv:2406.18116](https://arxiv.org/abs/2406.18116) · [GitHub](https://github.com/AndyChiangSH/BADGE) |
| LSTM-BPNN + SHAP 桌球 | [PMC10352295](https://pmc.ncbi.nlm.nih.gov/articles/PMC10352295/) |
| OpenTT Dataset | [arXiv:2512.19327](https://arxiv.org/abs/2512.19327) |
| Logit Adjustment ICLR 2021 | [arXiv:2007.07314](https://arxiv.org/abs/2007.07314) |
| LDAM-DRW NeurIPS 2019 | [arXiv:1906.07413](https://arxiv.org/abs/1906.07413) |
| PolyLoss ICLR 2022 | [arXiv:2204.12511](https://arxiv.org/abs/2204.12511) |
| Threshold Tuning for F1 | [arXiv:1402.1892](https://arxiv.org/abs/1402.1892) |
| Uncertainty Weighting CVPR 2018 | [arXiv:1705.07115](https://arxiv.org/abs/1705.07115) |
| PCGrad NeurIPS 2020 | [arXiv:2001.06782](https://arxiv.org/abs/2001.06782) |
| Nash-MTL ICML 2022 | [arXiv:2202.01017](https://arxiv.org/abs/2202.01017) |
| Model Soups ICML 2022 | [arXiv:2203.05482](https://arxiv.org/abs/2203.05482) |
| SWA UAI 2018 | [arXiv:1803.05407](https://arxiv.org/abs/1803.05407) |
| xLSTM NeurIPS 2024 | [arXiv:2405.04517](https://arxiv.org/abs/2405.04517) |
| CatBoost NeurIPS 2017 | [arXiv:1706.09516](https://arxiv.org/abs/1706.09516) |
| TabPFN-v2 | [arXiv:2502.17361](https://arxiv.org/abs/2502.17361) |
| Soccer Foundation Model | [arXiv:2407.14558](https://arxiv.org/abs/2407.14558) |
| ScoutGPT Match-as-Language | [arXiv:2603.15212](https://arxiv.org/abs/2603.15212) |
| Deep AUC Maximization | [arXiv:2012.03173](https://arxiv.org/abs/2012.03173) |
| AdapTable TTA ICML 2024 | [arXiv:2407.10784](https://arxiv.org/abs/2407.10784) |
| Distribution Shift Tabular | [arXiv:2508.19486](https://arxiv.org/abs/2508.19486) |
| CoLES Contrastive SSL | [arXiv:2002.08232](https://arxiv.org/abs/2002.08232) |
| StratifiedGroupKFold | [sklearn docs](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.LeaveOneGroupOut.html) |
| AI CUP 2025 Table Tennis 30th | [GitHub](https://github.com/yuchen0515/AI_CUP_2025_Table_Tennis) · [T-Brain](https://tbrain.trendmicro.com.tw/Competitions/Details/39) |
| LazOof69/pingpong（同場競賽）| [GitHub](https://github.com/LazOof69/pingpong) |
| Claraa1110/table-tennis-rally | [GitHub](https://github.com/Claraa1110/table-tennis-rally-prediction) |
| lqi234488/AICUP-2026 TF | [GitHub](https://github.com/lqi234488/AICUP-2026-Table-Tennis-Prediction) |
| Public vs Private LB | [DataCamp](https://campus.datacamp.com/courses/winning-a-kaggle-competition-in-python/kaggle-competitions-process) |
| KNN-HMM Real-time Stroke | [Springer Nature 2026](https://link.springer.com/article/10.1186/s40537-026-01396-7) |

---

*本知識庫由 Claude Sonnet 4.6 依據 web search、競賽公開 repo 分析、及本計畫 exp 系列實驗結果綜合撰寫，2026-05-30。可供後續 agent 直接查閱引用。*
