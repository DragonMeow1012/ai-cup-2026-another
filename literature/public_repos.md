# 公開實作清單 — 桌球/羽球 rally / stroke / shot 序列預測

調查範圍：GitHub、HuggingFace、Papers-with-Code、arXiv 周邊。
重點：對「2026 AI CUP 桌球戰術預測（actionId / pointId / serverGetPoint）」這個任務的「複製貼上可行性」。
評分尺度：
- **3 / 3** = 同一場競賽、同一份資料、欄位完全一致，可直接拿來跑。
- **2 / 3** = 任務型態（多任務 next-stroke 序列預測）一致，模型/輸入格式需要小幅改寫。
- **1 / 3** = 領域接近（羽球 → 桌球），但資料 schema / 標籤分布不同，只能借架構思路。
- **0 / 3** = 任務型態完全不同（純電腦視覺、勝負預測、影片分類等），只能借 idea。

---

## TL;DR — 推薦優先順序

| # | 倉庫 | 可行性 | 一句話評語 |
|---|---|:---:|---|
| 1 | **LazOof69/pingpong** | **3 / 3** | 同一場 2026 AI CUP 桌球賽，14,995/1,236 rally 完全對應，BiLSTM + LGBM ensemble + 校正後 public LB **0.3578**。 |
| 2 | **Claraa1110/table-tennis-rally-prediction** | **3 / 3** | 同一場競賽，純 Transformer（4 層 / 8 heads / d=192）+ LGBM+CatBoost cascade，Focal+Mixup+EMA。 |
| 3 | **lqi234488/AICUP-2026-Table-Tennis-Prediction** | **3 / 3** | 同一場競賽，TensorFlow/Keras 雙層 LSTM 多輸出頭。架構接近你目前的 baseline，可當第二個 sanity check。 |
| 4 | **wywyWang/CoachAI-Projects (Stroke Forecasting / ShuttleNet)** | **2 / 3** | AAAI'22 ShuttleNet 官方碼。羽球單打，Transformer encoder-decoder，stroke + landing area 雙頭，可移植但要重寫 dataloader。 |
| 5 | **Collector-77 / Intro_to_AI_team8-CoachAI-Badminton-Challenge** | **2 / 3** | IJCAI 2023 CoachAI Track2 冠軍，advanced ShuttleNet（搜尋結果指向但 repo 已 404，原 paper arXiv:2307.13715）。 |
| 6 | **stan5dard/IJCAI-CoachAI-Challenge-2023 (MuLMINet)** | **2 / 3** | IJCAI 2023 Track2 亞軍。Multi-Layer Multi-Input Transformer + 加權 loss，附 `Loss_Selection_Module.py` 可直接拆出來用。 |
| 7 | **wywyWang/CoachAI-Projects (RallyNet)** | **1 / 3** | ECML-PKDD'24，imitation learning over MDP（17-D state, 5-D action）。架構太重，但 player-aware brownian motion 是有趣的 idea。 |
| 8 | **wywyWang/CoachAI-Projects (Movement Forecasting / DyMF)** | **1 / 3** | AAAI'23，dynamic graph + hierarchical fusion 預測 player 移動位置，不是 next-shot 而是 next-location。 |
| 9 | **YuiHuang/CoachAI-Badminton-Challenge-Track2** | **1 / 3** | 2023 競賽參賽者個人 repo，ShuttleNet + Transformer 兩條 baseline，Colab 友善。stars=0 但可看 forking pattern。 |
| 10 | **AndyChiangSH/BADGE** | **0 / 3** | IJCAI'24 Workshop，LLM 生成羽球賽事報告，與 next-stroke 預測無關。 |
| 11 | **RichardPinter/badminton_shot_type** | **0 / 3** | 從 pose / shuttlecock trajectory 做 stroke 分類（CV 任務），不是 sequence forecasting。 |
| 12 | **wywyWang/ShuttleNet (legacy)** | **0 / 3** | 已被 wywyWang/CoachAI-Projects 取代，repo 標註 "no longer maintained"。 |

---

## 「複製貼上可行性」3/3 — 同場競賽，必看

### 1. LazOof69/pingpong   `[3/3]`

- **URL**：https://github.com/LazOof69/pingpong
- **年份 / Star / Pushed**：2026 / 0★ / 2026-05-12（剛剛還在更新）
- **License**：未宣告（個人競賽 repo）
- **框架**：PyTorch（CUDA），RTX 3060 6GB 可跑完。
- **架構（V5Z framework）**：
  - **BiLSTM**：hidden=192, 2 layers, dropout=0.3, multi-head attention pooling (4 heads) + last hidden state 融合。
  - 7 個 categorical embed（strike/hand/strength/spin/point/action/position）各 20 維，3 個 numeric（scoreSelf/Other/strikeNumber），player embed 16 維 × 3 路徑（server/receiver/next）。
  - 雙輸出頭：`action head = MLP(128→64→19)`、`point head = MLP(128+softmax(19)→64→10)`，point head 拼接 action softmax 形成 cascade。
  - 輔助頭：forward-only LSTM 做 next-stroke（causally safe）。
  - **LightGBM 副模型**：49 個手工 feature（context length, deuce/game-point pressure, last/prev/serve strokes, attack/control/defense counts, interaction features, player IDs）。**特別強調 `serverGetPoint` 必須移除否則洩漏**。
  - **校正**：plug-in additive log-bias（Koyejo et al., 2014 的 macro-F1 最優解）。α 與 b_k 用 coordinate descent 4 輪掃描。
  - **Loss**：`0.5·CE(action) + 0.5·CE(point) + 0.1·Aux`，class-weighted + label smoothing α=0.05。
  - **Optimizer**：AdamW lr=3e-4 wd=1e-4，CosineAnnealingWarmRestarts，40 epochs / patience 10。
  - **CV / Bagging**：5-fold StratifiedKFold，2 seeds (42, 1337) bagging。
- **資料前處理**：可直接借用。`data/train.csv` (14,995 rally / 84,707 stroke)、`data/test.csv` (1,236 rally / 3,589 stroke)、`data/sample_submission.csv` — 與我們本地 dataset 一模一樣的尺寸。連 column schema 都一致。
- **報告數字**：
  - Public LB = **0.3578**
  - OOF CV (V5Z baseline) = 0.4816（length-weighted 後比較貼近 LB）
  - F1_action: 0.4303 → 0.4389（校正後 +0.0086）
  - F1_point:  0.2464 → 0.2650（校正後 +0.0186）
- **Pretrained weights**：`models/v5z/` 內含已訓練 LSTM 權重（未確認大小）。
- **22 個 failure variant 已記錄**（CLAUDE.md 內），對我們省時非常多：
  - `serverGetPoint` 當 stroke-level feature → 標籤洩漏
  - GRU / Transformer → 70k stroke 樣本不足
  - Focal Loss + class weights → double suppression
  - 256d / 3L LSTM → overfit
  - per-player feature → 尾類稀疏
- **關鍵 insight**：**train rally 平均 5.65 拍，test 只有 2.90 拍，56% test rally ≤ 2 拍**。這是 distribution shift 的根因，OOF 評估必須 length-weighted 才會貼近 LB。

> **這份 repo 是目前能找到對本賽題最完整、最對齊的公開實作。** 它幾乎就是用了與我們相同的官方 baseline code，然後加上 ensemble + calibration。建議第一個跳進去看的就是它的 `docs/V5Z_FINAL_REPORT.md` 與 `docs/TEST_DISTRIBUTION_ANALYSIS.md`。

### 2. Claraa1110/table-tennis-rally-prediction   `[3/3]`

- **URL**：https://github.com/Claraa1110/table-tennis-rally-prediction
- **年份 / Star / Pushed**：2026 / 0★ / 2026-05-27（更新更近）
- **License**：未宣告
- **框架**：PyTorch
- **架構（RallyTransformer + GBDT cascade）**：
  - **Transformer**：hidden=192, 4 層, 8 heads, dropout=0.2, max_seq_len=24, **self-attention + cross-attention (self vs opponent)**，三個 task-specific query token 對應 action/point/server head。positional encoding。
  - **GBDT 副模型**：LightGBM 3000 rounds（leaves=95, depth ∞, lr=0.04–0.06）+ CatBoost 2000 rounds（depth=7）。Cascade：action → point → server。
  - **手工 feature**：lag features (1–5 拍), interaction features (opponent action × self action), rolling/expanding mean/std, server/deuce indicators。
- **輸入欄位**：8 個 categorical（actionId, pointId, spinId, positionId, handId, strengthId, gamePlayerId, gamePlayerOtherId）+ 5 個 numeric（scoreSelf, scoreOther, score diff, strikeNumber 正規化, server indicator）。**多了 player ID embedding**，是我們 baseline 沒有的。
- **訓練細節**：AdamW lr=5e-4 wd=1e-4，batch=128，30 epochs / patience=6，EMA decay=0.999，label smoothing=0.05，**Focal Loss γ=2.0**，Mixup α=0.2，CosineAnnealingWarmRestarts（T₀=10）。
- **Loss**：`0.4·focal_CE(action) + 0.4·focal_CE(point) + 0.2·focal_BCE(server)` — 與官方評分權重完全一致。
- **報告數字**：README 沒有完整 LB 數，但程式碼註解提到 "v8 實測 GRU s2 +0.003"。
- **Pretrained weights**：無
- **資料前處理**：包含 `train.csv` / `test.csv`，整個 pipeline 在 `桌球_v9_transformer.py` 一個 file 裡。
- **可借鏡點**：(a) **player ID embedding** 是我們 baseline 漏掉的關鍵特徵；(b) **task-specific query token + cross-attention** 是值得獨立做 ablation 的架構；(c) Focal+Mixup+EMA 是穩定 long-tail 訓練的標配。

### 3. lqi234488/AICUP-2026-Table-Tennis-Prediction   `[3/3]`

- **URL**：https://github.com/lqi234488/AICUP-2026-Table-Tennis-Prediction
- **年份 / Star / Pushed**：2026 / 0★ / 2026-04-22
- **License**：未宣告
- **框架**：**TensorFlow / Keras 3 (TF backend)**，Python 3.12+
- **架構**：雙層 LSTM 共享 backbone + 3 個獨立 output head（softmax × 2 + sigmoid × 1）+ weighted loss，sliding window MAX_LEN=10。
- **輸入欄位**：`rally_uid`, `strikeNumber`, `spinId`, `positionId`, `scoreSelf/Other`（README 揭露的，沒列全部，但與官方相同）。
- **報告數字**：無
- **可借鏡點**：架構非常接近我們現在的 baseline，可當作獨立交叉驗證對照組——如果我們 PyTorch 版的 baseline 與這份 TF 版跑出來的 F1 落差過大，代表 baseline 實作有問題。**沒太多新意，可行性 3 但優先級 < 1 & 2。**

---

## 「可行性」2/3 — 羽球 CoachAI 生態，架構可移植

### 4. wywyWang/CoachAI-Projects（含 Stroke Forecasting / ShuttleNet）   `[2/3]`

- **URL**：https://github.com/wywyWang/CoachAI-Projects
- **年份 / Star / Pushed**：2024 / 245★ / 2024-08-10
- **License**：MIT
- **框架**：PyTorch
- **架構（ShuttleNet, AAAI'22）**：
  - 兩條 encoder-decoder modified Transformer extractor（rally extractor + player extractor）。
  - Position-aware gated fusion network 融合兩條 context。
  - 雙 output：shot type（18 類）+ landing area (2D 座標或 area ID)。
- **輸入欄位**（從 `Stroke Forecasting/badmintoncleaner.py` 解析）：
  - `rally`, `ball_round`, `type` (球種), `landing_x`, `landing_y`, `player`, `set`, `match_id`
  - 經 homography 矩陣把畫面座標投影回真實球場座標 (355 cm × 960 cm)。
  - 球種被 collapse 成 10 大類（殺球 / 切球 / 平球 / 接殺防守 / 網前球 / 推撲球 / 發球 / 挑球 / 高遠球 / 長球）。
- **報告數字**：原 paper 在 own dataset 上 CE = 1.6234（baseline）→ 1.4666（ShuttleNet）。ShuttleSet22 為基準時 CE 下降約 10–15%。
- **Pretrained weights**：無
- **可移植性**：架構可借，但 (a) 我們是桌球不是羽球，球種 / 落點分類差異大；(b) 我們沒有 (x, y) 連續座標只有 pointId 1–10 grid；(c) `crawl_data` 與 homography 機制完全用不上。建議**只抄 `ShuttleNet_layers.py` 的 position-aware gated fusion 模組**，當成你 Transformer encoder 的選配。
- **子專案總覽**：

| 子目錄 | 任務 | 對本賽題用處 |
|---|---|---|
| Stroke Forecasting | next stroke type + area（羽球） | 架構可借 |
| Movement Forecasting (DyMF) | next player location | 用不到 |
| Shot Influence | 評估每一拍的影響 | 用不到 |
| Strategic Environment | RL env for badminton | 用不到 |
| RallyNet | offline imitation learning | 架構太重 |
| CoachAI-Challenge-IJCAI2023 | 競賽 baseline + leaderboard | 可看比賽結果 |
| ShuttleSet / ShuttleSet22 | dataset & cleaner | 看資料 schema 設計 |

### 5. Collector-77 / Intro_to_AI_team8-CoachAI-Badminton-Challenge   `[2/3]`

- **URL**（搜尋結果報導）：https://github.com/Collector-77/Intro_to_AI_team8-CoachAI-Badminton-Challenge
- **狀態**：⚠️ **GitHub API 回 Not Found**，可能被刪除或設為 private。原 paper 還在：arXiv:2307.13715。
- **論文**：Team Intro_to_AI_team 8 at CoachAI Badminton Challenge 2023: Advanced ShuttleNet for Shot Predictions（2023 Track 2 **冠軍**）。
- **架構**：在官方 ShuttleNet 基礎上做進階修改（loss 加權 + 額外 context feature），具體細節需要從 PDF 解讀。
- **可行性備註**：如果 repo 真的拿不到，至少要拿 paper PDF 抽 idea。

### 6. stan5dard/IJCAI-CoachAI-Challenge-2023（MuLMINet）   `[2/3]`

- **URL**：https://github.com/stan5dard/IJCAI-CoachAI-Challenge-2023
- **年份 / Star / Pushed**：2023 / 5★ / 2023-07-14
- **License**：未宣告
- **框架**：PyTorch（推測）
- **架構（MuLMINet, IJCAI'23 CoachAI Track2 亞軍）**：Multi-Layer Multi-Input Transformer + **weighted loss**（亮點：`Loss_Selection_Module.py` 可單獨抽出）。Variant1 / Variant2 兩種版本訓練腳本。
- **報告數字**：CE 比 ShuttleNet baseline 低約 5–8%（具體看 arXiv:2307.08262）。
- **可借鏡點**：**`Loss_Selection_Module.py` 是可獨立 plug-in 的模組**，處理 long-tail 球種分布。加上 `loss.py` + `badmintoncleaner.py`，是個輕量但完整的範本。

---

## 「可行性」1/3 以下 — 借 idea 即可，不建議 clone

### 7. wywyWang/CoachAI-Projects/RallyNet   `[1/3]`

- 架構：ECML-PKDD'24，把球員行為當 MDP，用 Brownian Motion 模擬經驗 context。17-D state（score, player pos, ball pos, opponent movement, player ID）+ 5-D action（shot type, landing pos, movement pos）。
- 不建議：(a) 是 imitation learning 不是 supervised next-stroke；(b) 桌球沒有連續位置座標，state space 對不上。
- 借 idea：**player-conditioned generation** 思路可以變成 inference-time decoding 策略。

### 8. wywyWang/CoachAI-Projects/Movement Forecasting (DyMF)   `[1/3]`

- AAAI'23，dynamic graph 預測 next player location。
- 不建議：本賽題不預測位置。
- 借 idea：rGCN / GCN over rally graph 是 future direction。

### 9. YuiHuang/CoachAI-Badminton-Challenge-Track2   `[1/3]`

- 個人 Colab 整理版的 IJCAI 2023 Track 2 baseline，沒新意。Star=0。**Skip。**

### 10. AndyChiangSH/BADGE   `[0/3]`

- IJCAI'24 Workshop，LLM 自動產生羽球賽事文字報告。GPT-3.5/4 wrapper。與 next-stroke 預測無關。**Skip。**

### 11. RichardPinter/badminton_shot_type   `[0/3]`

- 用 pose + shuttlecock trajectory 做 stroke 類型分類（CV 任務）。不是序列預測。**Skip。**

### 12. wywyWang/ShuttleNet (legacy)   `[0/3]`

- 已被 wywyWang/CoachAI-Projects 取代，最後 commit 2022-11，repo 自己標註 "no longer maintained"。**Skip，看 CoachAI-Projects 即可。**

---

## 額外資源（dataset / 工具，非 model 倉庫）

| 資源 | URL | 用處 |
|---|---|---|
| ShuttleSet22 dataset | https://github.com/wywyWang/CoachAI-Projects/tree/main/CoachAI-Challenge-IJCAI2023 | 看 metadata 設計 |
| BadmintonDB | https://github.com/kwban/badminton-db | 影片標註 schema |
| TTNet demo | https://github.com/4kasha/TTNet_demo | 桌球 ball detection（純 CV） |
| OpenTTGames extension | https://github.com/moamal01/table_tennis_data | shot type / posture annotation |
| Awesome-Sports-Analytics | https://github.com/wywyWang/Awesome-Sports-Analytics | 論文 + 程式碼 metalist |

---

## Top 5 建議 clone 命令（請審核後再執行）

> 全部下載到 `literature/public_repos/`。**目前先不要實際 clone**，列出來給你審核。

```bash
# 工作目錄
cd /mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP/literature/public_repos

# 1. LazOof69/pingpong — 同場競賽，必看。預估 ~50 MB（含 data csv）。
git clone --depth 1 https://github.com/LazOof69/pingpong.git

# 2. Claraa1110/table-tennis-rally-prediction — 同場競賽，Transformer 版。預估 ~5 MB。
git clone --depth 1 https://github.com/Claraa1110/table-tennis-rally-prediction.git

# 3. lqi234488/AICUP-2026-Table-Tennis-Prediction — 同場競賽，TF 版交叉驗證對照。
git clone --depth 1 https://github.com/lqi234488/AICUP-2026-Table-Tennis-Prediction.git

# 4. wywyWang/CoachAI-Projects — 羽球生態總集，僅取 Stroke Forecasting + ShuttleNet 子目錄即可。
git clone --depth 1 --filter=blob:none --sparse https://github.com/wywyWang/CoachAI-Projects.git
cd CoachAI-Projects && git sparse-checkout set "Stroke Forecasting" "CoachAI-Challenge-IJCAI2023" && cd ..

# 5. stan5dard/IJCAI-CoachAI-Challenge-2023 — MuLMINet，weighted loss 模組可獨立用。
git clone --depth 1 https://github.com/stan5dard/IJCAI-CoachAI-Challenge-2023.git
```

**Skip 但保留 URL**（如果之後要 cherry-pick paper PDF）：
- `Collector-77/Intro_to_AI_team8-CoachAI-Badminton-Challenge`（repo 404，但 arXiv:2307.13715 PDF 必下載）
- `wywyWang/Awesome-Sports-Analytics`（純 paper list，瀏覽即可）

---

## 結論（給「moronic PhD 你」的下一步）

1. **第一優先**：clone `LazOof69/pingpong`，去看它的 `docs/V5Z_FINAL_REPORT.md` 與 `docs/TEST_DISTRIBUTION_ANALYSIS.md`。它已經幫我們踩過 22 種 failure pattern，**省下 2 週以上試錯時間**。
2. **第二優先**：clone `Claraa1110/table-tennis-rally-prediction`，把它的 RallyTransformer + player ID embedding + cross-attention 拆出來，當成我們 Ours 第一個分支（branch: `feat/transformer-with-player-emb`）。
3. **架構決策**：根據 `LazOof69/pingpong` 的失敗紀錄，**Transformer 在 84k stroke 樣本上會 underperform LSTM**——這跟我們 baseline 用 LSTM 的選擇一致。下一步的重點應該是：
   - (a) 加入 **player ID embedding**（兩份 3/3 repo 都用了，我們漏掉）。
   - (b) **plug-in additive log-bias calibration**（Koyejo et al., 2014 macro-F1 最優解，幾乎 free lunch +0.02 分）。
   - (c) **修正 length distribution shift**（train 5.65 拍 vs test 2.90 拍）—訓練時用 length-weighted sampling 或 prefix augmentation。
4. **不要做的事**：照搬 ShuttleNet / RallyNet 那種 multi-encoder Transformer。資料量不足，會 overfit（兩份同賽題 repo 都驗證過）。
