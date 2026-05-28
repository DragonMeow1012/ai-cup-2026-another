# 2026 AICUP 桌球逐拍預測 — Top-20「3 分必試」清單

> 從 `papers.md` 全部 3 分論文挑出 20 篇最值得立即實作的論文，附「如何在本任務落地」段落與 hyperparam 起手點。
> 本任務：rally 短序列（train 5.65 拍 / test 3.07 拍）、純 categorical 特徵、三任務 (actionId 19 類 macro-F1 + pointId 10 類 macro-F1 + serverGetPoint AUC)。

---

## 1. ShuttleNet (arXiv:2112.01044)

**為何必試**：同一賽題前身（CoachAI 2023 Track 2 的官方 baseline）；rally + 雙球員 + position-aware fusion 直接套用。

**落地方式**：
1. 將 `actionId, pointId, server/receiver_playerID, score_diff, ball_round` 各自 embedding（dim=64）拼接成每拍 token。
2. 用 2 個 Transformer encoder：**Rally Extractor** (TRE) 看 full sequence，**Player Extractor** (TPE) 用 mask 分離 server / receiver。
3. **Position-aware Gated Fusion (PGFN)**：α = σ(W·[h_TRE, h_TPE, pos_emb])，融合輸出。
4. 三個 head：actionId（19-way softmax+LA loss）、pointId（10-way）、serverGetPoint（sigmoid）。

**起手 hyperparams**：d_model=128, n_heads=4, n_layers=3, dropout=0.2, lr=5e-4 AdamW, warmup 1k steps, batch=128, epochs=50, label smoothing=0.05。

---

## 2. ShuttleSet (arXiv:2306.04948) — 預訓練資源

**為何必試**：36,492 拍人工標註的羽球資料，可作為 domain pretraining；類別系統相近。

**落地方式**：
1. 對 ShuttleSet 18 球種 → 本任務 19 類做映射表（手動 + 同義匹配）。
2. 用 ShuttleSet 預訓練第 1 步的 ShuttleNet backbone（MLM 風格：隨機 mask 15% 球種，預測還原），50 epochs。
3. 用本任務資料 fine-tune，lr 降到 1e-4，凍結 embedding 層 5 epochs 後解凍。

**起手 hyperparams**：mask ratio=0.15, span=1, pretrain epochs=50, fine-tune lr=1e-4, head lr=5e-4 (differential lr)。

---

## 3. ShuttleSet22 / Benchmarking Stroke Forecasting (arXiv:2306.15664)

**為何必試**：包含 CoachAI 2023 完整 baseline 比較，包括 LSTM / Transformer / ShuttleNet 各種設定。

**落地方式**：
1. 把它的 5 個 baseline 全部 reproduce 一次（LSTM、Transformer、ShuttleNet、DyMF、CFLite）。
2. 用相同 evaluation protocol 在本任務 train 上做 5-fold CV，挑最佳前 3 個放進 stack。

**起手 hyperparams**：seq_len=padded to 10, eval prefix=3,4,5（模擬 test 3.07）。

---

## 4. DyMF: Dynamic Graphs and Hierarchical Fusion (arXiv:2211.12217)

**為何必試**：在球種預測上強於 ShuttleNet；可作為 ensemble 異質成員。

**落地方式**：
1. 雖然原作有 court coordinate，但本任務 pointId（落點 10 類）可作為 discrete 位置 proxy。
2. 建一個 **Player Movements graph**：節點 = {server, receiver}, 邊權 = 過去 K 拍同 pointId 比例。
3. Hierarchical fusion：先做 player-pair fusion，再做 rally-progress fusion。

**起手 hyperparams**：K=5, GAT heads=4, hidden=128, fusion 用 gated additive。

---

## 5. SportsNGEN (arXiv:2403.12977) — Decoder-only 次拍生成

**為何必試**：tennis rally 的 decoder transformer 模擬，與本任務結構幾乎一樣。

**落地方式**：
1. 把 rally token 化：`[BOS] (a1,p1,sv1) (a2,p2,sv2) ... [EOS]`，每個 tuple 用三個 vocab 共享 embedding。
2. 訓 causal LM：下一拍預測（任務 1+2 聯合），加上 rally-end 分類器（任務 3）。
3. 推理：把 test prefix 餵入，取 next-token distribution 作為 prediction，**含蓄校準**：對 19 類做 logit adjustment 並按 macro-F1 校 threshold。

**起手 hyperparams**：6 layer decoder, d=256, n_head=8, lr=3e-4, AdamW β2=0.95, dropout 0.1, batch 64, 80 epochs。

---

## 6. A Foundation Model for Soccer (arXiv:2407.14558)

**為何必試**：證明小領域用 next-action transformer 預訓練可學出有用 action embedding，本任務直接套用。

**落地方式**：
1. 將所有 train rallies 拼成 mega-sequence（用 [SEP] 隔開），訓 decoder LM 100 epochs。
2. 用學到的 action embedding 初始化下游 ShuttleNet 的 action embedding 表。
3. 額外：學到的 player embedding（如有 player ID）作為 stack feature 給 CatBoost。

**起手 hyperparams**：6 layer, d_model=256, vocab=19+10+512(player), 50K iterations, lr cosine 1e-3→1e-5。

---

## 7. TabPFN-v2 (arXiv:2502.17361 closer-look, 原模型 NeurIPS 2024)

**為何必試**：本任務樣本量（14,995 rallies）在 TabPFNv2 甜蜜點；in-context learning 不需訓練，可立即出 baseline。

**落地方式**：
1. 為每個 rally 抽 hand-crafted **aggregated features**（last_action, last_point, n_shots, server_id, receiver_id, score_diff, last_3_action_bigram, ...），共 ~50 個 categorical/ordinal features。
2. 把整個 train set 當作 context，把 test rally 一個個推進 TabPFNv2 預測。
3. 三個任務各跑一次（actionId 19 類、pointId 10 類、serverGetPoint binary）。

**起手 hyperparams**：N_ensembles=8, no fine-tune；如 OOM 則 sample 8000 rows 做 context（多次重抽再 average）。

---

## 8. TabM (arXiv:2410.24210)

**為何必試**：2024 ICLR SOTA tabular DL；BatchEnsemble-style 共享參數，比 GBDT 強。

**落地方式**：
1. 跟 TabPFN 用同一組 aggregated features；加入 categorical → one-hot 或 entity embedding。
2. TabM 訓 100 epochs，3 個任務獨立訓三組（或共享 backbone + 3 head）。
3. 把 OOF 預測拼進 stacking 第二層。

**起手 hyperparams**：k=32 ensembles, hidden=512, 5 MLP blocks, dropout 0.2, lr 1e-3 AdamW, batch 128, epochs 100。

---

## 9. TabR (arXiv:2307.14338)

**為何必試**：retrieval-based tabular DL；對 tail class 特別有幫助（少數類可從鄰居檢索資訊）。

**落地方式**：
1. 用 player_id 與 last-action bigram 構造 anchor embedding。
2. TabR 在訓練時自動 retrieve top-k 相似 rally，用其 features+labels 增強預測。
3. **關鍵 trick**：每個 batch 內 retrieve from train pool（不能 retrieve test 防 leak）。

**起手 hyperparams**：k=32 neighbors, encoder hidden=256, 4 layers, lr 1e-3。

---

## 10. FT-TabPFN (arXiv:2406.06891)

**為何必試**：原 TabPFN 處理 categorical 較弱，FT-TabPFN 加 feature tokenization；本任務全 categorical。

**落地方式**：
1. 用 FT-TabPFN tokenize 所有 categorical features（每類別獨立 embedding）。
2. 對本任務微調（labelled samples 跑 200 epochs fine-tune）。
3. 三個任務各一個 fine-tuned checkpoint。

**起手 hyperparams**：feature emb dim=64, fine-tune lr=1e-4, classification head dropout=0.3。

---

## 11. xLSTM (arXiv:2405.04517)

**為何必試**：在短序列上 mLSTM 經常勝過 transformer，且可平行；本任務序列 3-6 拍是其甜蜜點。

**落地方式**：
1. 替換掉 ShuttleNet 的 transformer encoder，改用 mLSTM (2 blocks) + sLSTM (1 block) 混合。
2. exponential gating + matrix memory 能記住雙球員交替的長期 pattern。
3. 三個 task head 並行。

**起手 hyperparams**：d_model=128, mLSTM:sLSTM=2:1, dropout 0.15, lr 1e-3 AdamW，加 weight decay 0.01。

---

## 12. Long-tail Learning via Logit Adjustment (arXiv:2007.07314)

**為何必試**：task1 (19 類極長尾) 直接適用；訓練只加 prior offset，推理不變，幾乎免費漲分。

**落地方式**：
1. 統計每類 prior p_y（train 上的頻次）。
2. 損失：CE(softmax(z + log p_y), y)；推理直接 argmax z。
3. 在 task2 (10 類) 同樣套用。
4. **進階**：與 LDAM-DRW 兩階段 schedule 結合：前 80% epoch CE，後 20% epoch LDAM+LA。

**起手 hyperparams**：τ=1.0 (LA scaling), DRW start epoch=80% of total。

---

## 13. PolyLoss (arXiv:2204.12511)

**為何必試**：只多 1 行 code、1 個超參，常見 +0.5~1% 漲分；本任務三個 head 都可用。

**落地方式**：
1. 把 CE loss 改為 Poly-1：`L = CE + ε·(1 - p_y)`，其中 p_y 是正確類別 softmax 機率。
2. 對 task1/task2 用 Poly-1；對 task3 用 Poly-BCE。
3. ε 在 {-1, 0.5, 1, 2} 上 sweep。

**起手 hyperparams**：ε=1.0 起手, 與 LA loss 同時用（兩者正交）。

---

## 14. Class-Balanced Loss (CB-Loss, arXiv:1901.05555)

**為何必試**：簡單但廣泛有效；本任務 task1/task2 都長尾。

**落地方式**：
1. 計算每類有效樣本數 E_y = (1-β^n_y)/(1-β)；權重 w_y = 1/E_y。
2. 用 weighted CE 訓練。
3. 與 LA 互補可同時用（CB 是 re-weight，LA 是 re-margin）。

**起手 hyperparams**：β=0.999；β 從 {0.9, 0.99, 0.999, 0.9999} sweep。

---

## 15. Decoupling Representation and Classifier (arXiv:1910.09217)

**為何必試**：long-tail 訓練的 textbook recipe；instance-balance 學 representation 比 class-balance 強，分階段是關鍵。

**落地方式**：
1. **Stage 1**：用 instance-balanced sampling + plain CE 訓 backbone 80 epochs。
2. **Stage 2**：凍結 backbone，用 cRT (class-balanced retraining) 或 τ-norm（對 classifier 權重做 normalization）微調 classifier 10 epochs。
3. 對 task1/task2 都做兩階段。

**起手 hyperparams**：τ-norm 的 τ=1.0；cRT 用 class-balanced sampler。

---

## 16. Uncertainty Weighting (Kendall, arXiv:1705.07115) + Analytical UW-SO (arXiv:2408.07985)

**為何必試**：三任務 0.4/0.4/0.2 是「評分權重」不一定是「訓練最佳權重」；UW-SO 自動學最佳 σ。

**落地方式**：
1. 三任務 loss：L = Σ (1/2σ_i² · L_i + log σ_i)，把 log σ_i 作可學參數。
2. UW-SO 變體：對每個 σ_i 用 softmax 正規化加溫度 T。
3. 監控訓練曲線：若某任務 σ 暴增說明訓不好，需排查。

**起手 hyperparams**：log_σ 初始 0；T (temperature)=2.0。

---

## 17. CAGrad (arXiv:2110.14048) + Nash-MTL (arXiv:2202.01017)

**為何必試**：三任務（兩個多分類 + 一個 binary）梯度可能衝突；CAGrad/Nash-MTL 提供 conflict-averse 更新。

**落地方式**：
1. 在 shared backbone 上計算 3 個 task gradients g_1, g_2, g_3。
2. CAGrad 求解 min_{d} max_i (g_i^T d) - c·||d||^2，得到更新方向。
3. 或 Nash-MTL 求解 bargaining solution。
4. 與 UW 共用：先 UW 學 σ_i，再用 CAGrad 求方向。

**起手 hyperparams**：CAGrad c=0.4；Nash-MTL 直接用論文 default。

---

## 18. CoLES: Contrastive Learning for Event Sequences (arXiv:2002.08232)

**為何必試**：rally 是離散事件序列，CoLES 自監督預訓練可學強表徵，特別有助於 tail class。

**落地方式**：
1. 對每個 rally，隨機抽兩個非重疊 sub-rally 作正例對；不同 rally 作負例。
2. 用 GRU/Transformer encoder 把 sub-rally 編成向量，infoNCE loss 預訓 30 epochs。
3. 用此 encoder 初始化下游 ShuttleNet/xLSTM 的 encoder。

**起手 hyperparams**：temperature τ=0.07, batch=512, encoder hidden=128, 預訓 lr=1e-3。

---

## 19. Thresholding Classifiers to Maximize F1 Score (arXiv:1402.1892) + Fβ Surrogate (arXiv:2104.01459)

**為何必試**：macro-F1 評分對 threshold 極敏感；OOF 預測上做 per-class threshold tuning 通常是「最後一哩」高 ROI。

**落地方式**：
1. 用 5-fold OOF 拿到全部 train 的 softmax 概率。
2. 對 task1/task2 每個類別獨立 grid-search 最佳 threshold（用 binary one-vs-rest F1）或用差分演化最大化 macro-F1。
3. **進階**：在訓練後期 5 epochs 換成 Fβ surrogate loss (β=1) 直接優化。

**起手 hyperparams**：grid 0.01 step；或用 scipy.optimize.differential_evolution。

---

## 20. SWA + Adaptive SWA (arXiv:1803.05407 + arXiv:2406.19092) + Model Soup (arXiv:2203.05482)

**為何必試**：零推理成本、零失敗風險的「最後一哩」；多模型訓練流程必加。

**落地方式**：
1. **SWA**：訓練後段 30% epochs 開始累積 running average of weights。
2. **Adaptive SWA**：每 epoch 評 val，若 SWA model val 變好才更新。
3. **Model Soup**：把不同超參（lr, seed, dropout, augmentation strength）訓出來的 best-val checkpoints 全部權重平均（uniform soup），如有時間試 greedy soup。
4. 對 ShuttleNet, TabM, xLSTM 三個架構都做 SWA + 各自架構內 soup。

**起手 hyperparams**：SWA start epoch=70% total, SWA lr=0.5× normal final lr；uniform soup 至少 6 個 candidates。

---

## 推薦整體 Pipeline（按優先級）

### Week 1：建立 baseline + EDA
- ShuttleNet baseline（#1）
- 確認 train/test rally 長度分布（5.65 vs 3.07）
- CatBoost baseline（task3 必跑；task1/task2 可作參考）

### Week 2：架構強化
- xLSTM (#11) 替換 encoder
- TabM (#8) 作為 aggregated-feature head
- TabPFN-v2 (#7) zero-shot 加進 stack

### Week 3：Long-tail 處理
- Logit Adjustment (#12) + PolyLoss (#13)
- CB-Loss (#14) 對 task1/task2
- Decouple training (#15) 兩階段

### Week 4：自監督預訓練
- ShuttleSet pretrain (#2)
- CoLES pretrain (#18)
- Soccer FM (#6) 風格的 next-action LM

### Week 5：Multi-task 優化
- UW-SO (#16)
- CAGrad + Nash-MTL (#17)

### Week 6：Stacking + 校準
- TabR (#9) / FT-TabPFN (#10) 加入 stack
- DyMF (#4) 異質 ensemble 成員
- SportsNGEN-style decoder LM (#5) 作為 stack member

### Week 7：Final mile
- F1 threshold tuning (#19)
- SWA + Model Soup (#20)
- TTA / Calibration 收尾

---

## 預期增益（保守估計）

| 階段 | 預期相對提升 (總分) |
|---|---|
| ShuttleNet baseline | +0.0 (基準) |
| + Logit Adjustment + PolyLoss | +1.5~2.5% |
| + xLSTM / TabM ensemble | +1.0~1.5% |
| + ShuttleSet 預訓練 | +1.0~2.0% |
| + UW-SO + CAGrad | +0.5~1.0% |
| + Threshold tuning + SWA | +0.5~1.0% |
| **合計** | **+4.5~8.0%** |

實際提升取決於 baseline 起始水位與資料雜訊；上述為從 leaderboard 經驗推估。
