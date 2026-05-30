# 外部資料與預訓練資源偵察報告

> 任務：「桌球逐拍預測」(actionId / pointId / serverGetPoint)  
> 撰寫日期：2026-05-30  
> 研究方法：Web 搜索 + 原始 README / GitHub API 逐源查核

---

## 目錄
1. [公開桌球逐拍資料集](#1-公開桌球逐拍資料集)
2. [同構羽球資料集（可做遷移/預訓練）](#2-同構羽球資料集)
3. [預訓練模型與權重](#3-預訓練模型與權重)
4. [授權與競賽合規摘要](#4-授權與競賽合規摘要)
5. [可行性排序 Top 3](#5-可行性排序-top-3)

---

## 1. 公開桌球逐拍資料集

### 1.1 Extended OpenTTGames Dataset（2025年12月）
- **來源**: [arXiv 2512.19327](https://arxiv.org/abs/2512.19327) | [GitHub: moamal01/table_tennis_data](https://github.com/moamal01/table_tennis_data)
- **資料規模**: 12 支影片（5 訓練 + 7 測試）、1,457 筆逐拍標註、282 個 rally 結局
- **格式**: JSON 幀級別標註（非 tabular CSV），建立在 OpenTTGames 影片上
- **欄位結構**:
  - 球種：`[side]_[hand]_[stroke]_[lean]_[feet]`，例如 `left_forehand_loop_neutral_both_feet_planted`
  - Rally 結局：winner / out / net / double_bounce
  - 球反彈、越網事件（幀號）
  - **無**：落點座標/區域、比分序列、旋轉力道、正反手獨立欄位
- **License**: CC BY-NC-SA 4.0（非商業可用、修改須相同授權）
- **合規分類**: **不可用於商業競賽**；若 AI CUP 屬非商業學術競賽，需確認主辦方許可
- **對本題用途**: 欄位不對應（無 landing_area / score）；僅供影片動作分類，無法直接接入 tabular 預測管線

### 1.2 TTSwing Dataset（2024）
- **來源**: [Nature Scientific Data](https://www.nature.com/articles/s41597-025-04680-y) | [Dryad: 10.5061/dryad.0zpc8677f](https://doi.org/10.5061/dryad.0zpc8677f) | [GitHub: DEPhantom/TTSWING](https://github.com/DEPhantom/TTSWING)
- **資料規模**: 近 100 位精英球員的球拍運動學資料（IMU / 3D 姿態）
- **格式**: 感測器時間序列（3D 位置 33 個地標）；非逐拍戰術標註
- **欄位結構**: 3D 骨架座標、球拍-球接觸幀、揮拍時間序列；**無**球種、落點、比分
- **License**: Creative Commons（Dryad，可免費下載）
- **合規分類**: **可立即下載**，但欄位不對應本題
- **對本題用途**: 不適用（運動學，非戰術資料）

### 1.3 P2ANet（Table Tennis Dense Action Dataset，2022–2024）
- **來源**: [arXiv 2207.12730](https://arxiv.org/html/2207.12730v2)
- **資料規模**: 2,721 段影片（272 小時）、139,075 個標註動作段、14 種細粒度球種
- **格式**: 影片幀標註；無 tabular 落點 / 比分欄位
- **License**: 未公開明確 license；論文未附下載連結
- **合規分類**: **不明確，需聯絡作者**
- **對本題用途**: 球種分類有參考，但無落點 / 比分 tabular 欄位

### 1.4 OpenTTGames（原始版，TTNet, 2020）
- **來源**: [TTNet CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021W/CVSports/)
- **資料規模**: 12 支影片，含球彈跳 / 越網事件座標
- **欄位**: bounce / net 事件幀座標；無球種分類、落點區域、比分
- **License**: CC BY-NC-SA 4.0
- **合規分類**: **不可商業使用**
- **對本題用途**: 欄位不對應

### 1.5 OSAI Dataset（Tokyo 2020 / Bundesliga，論文用）
- **來源**: [arXiv 2303.16776](https://ar5iv.labs.arxiv.org/html/2303.16776)
- **資料規模**: 約 2,225 rallies / 10,517 shots（23 場比賽）；含球種類型、9 區落點、比分
- **格式**: 結構化特徵（非純影片）；論文達到球種 57.2%、落點 42.8% 預測準確率
- **License**: **受限存取**（需向 OSAI 申請授權，論文致謝語為「感謝 OSAI 團隊授予使用許可」）
- **合規分類**: **需申請；不確定競賽可用性**
- **對本題用途**: 欄位最接近本題（球種 + 9 區落點 + 比分），但資料不公開

### 1.6 小結：桌球逐拍 tabular 資料
**找不到「可立即下載」且包含「球種 + 落點區域 + 比分 + 發球方」的公開 tabular 桌球資料集。** 所有找到的桌球資料集均以影片標註為主，缺少 landing_area 或 score 等本題關鍵欄位。

---

## 2. 同構羽球資料集

### 2.1 ShuttleSet（KDD 2023）★★★ 最重要資源
- **來源**: [arXiv 2306.04948](https://arxiv.org/abs/2306.04948) | [GitHub: wywyWang/CoachAI-Projects/ShuttleSet](https://github.com/wywyWang/CoachAI-Projects/tree/main/ShuttleSet)
- **資料規模**: 44 場比賽、104 局、3,685 rallies、**36,492 筆逐拍記錄**（2018-2021，27 名世界頂尖球員）
- **格式**: CSV（已確認 GitHub `set/` 子目錄下有實際資料檔）
- **欄位結構**（已透過 README 查核，完整列出）:

| 欄位 | 說明 | 本題對應 |
|------|------|----------|
| rally | Rally 序號 | rally |
| ball_round | 拍序 | ball_round |
| roundscore_A / B | 即時比分 | 比分 |
| player | 擊球方 (A/B) | server/receiver |
| type | 球種（18 類，含短發球/長發球/殺球/切球/推球等） | actionId |
| aroundhead | 繞頭擊球 | 旋轉修飾 |
| backhand | 反手 | 正反拍 |
| landing_height | 落點高低（0/1） | — |
| landing_area | 落點格（grid 編號） | **pointId** |
| landing_x / y | 落點座標 | 連續落點 |
| lose_reason | Rally 終結原因 | — |
| getpoint_player | 得分方 | serverGetPoint |
| player_location_area | 擊球方站位區 | 站位 |
| opponent_location_area | 對手站位區 | 對手站位 |

- **License**: Code 為 MIT License（CoachAI-Projects repo）；資料集本身授權未明示，但資料已直接存放於 GitHub 公開 repo 中可下載
- **合規分類**: **可立即下載**（GitHub 公開 repo，無需申請）；競賽合規性需向主辦確認，但 code MIT 授權寬鬆

### 2.2 ShuttleSet22 / CoachAI Badminton Challenge 2023（IJCAI 2023 Track 2）★★★
- **來源**: [arXiv 2306.15664](https://arxiv.org/abs/2306.15664) | [GitHub: CoachAI-Challenge-IJCAI2023](https://github.com/wywyWang/CoachAI-Projects/tree/main/CoachAI-Challenge-IJCAI2023) | [競賽官網](https://sites.google.com/view/coachai-challenge-2023/)
- **資料規模**: 58 場比賽、35 名球員；訓練 30,172 筆 / 2,888 rallies，驗證 1,400 筆，測試 2,040 筆
- **格式**: CSV（train.csv / val.csv / test.csv）
- **欄位結構**（已透過 README 查核）: 與 ShuttleSet 相同，另加 `match_id`、`rally_id`、`rally_length`、`set`
- **資料存取**: **需填寫 Google Form 申請**（https://forms.gle/znfgo4Bvp3t9h8wk9）；比賽後是否直接公開未確認
- **License**: 未明示（論文 CC BY-SA 4.0；資料待確認）
- **合規分類**: **需申請（Form）**；申請後應可取得
- **任務定義**: 輸入前 4 拍（type + landing_x/y），預測後續所有拍的 type 和 landing 座標——與本題高度同構

### 2.3 欄位對映：羽球 → 桌球

| 羽球欄位 | 本題欄位 | 對映方式 |
|----------|----------|----------|
| type（18 類） | actionId（桌球球種） | 分別 embedding 後 Transformer 共享 |
| landing_area | pointId（桌球落點） | 均為格子編號，直接對映 |
| getpoint_player | serverGetPoint | 二值分類，1:1 對映 |
| roundscore_A/B | 比分 | 直接對映 |
| player（A/B 交替） | server/receiver | 直接對映 |
| aroundhead + backhand | 旋轉 + 正反拍 | 直接對映 |

**羽球 pretrain → 桌球 finetune 可行性**: 兩者均為 turn-based rally，欄位結構幾乎同構，球種語義不同但 embedding 空間可遷移；ShuttleNet / MuLMINet 架構直接可在 ShuttleSet 上 pretrain 後替換球種 vocab finetune 於本題。

---

## 3. 預訓練模型與權重

### 3.1 ShuttleNet（AAAI 2022）
- **來源**: [arXiv 2112.01044](https://arxiv.org/abs/2112.01044) | [GitHub: wywyWang/ShuttleNet](https://github.com/wywyWang/ShuttleNet)（已遷移至 CoachAI-Projects/Stroke Forecasting）
- **架構**: 雙 Transformer encoder-decoder + position-aware gated fusion
- **預訓練 checkpoint**: **不提供**（README 僅說明訓練後存於 `model/{datetime}/`；未上傳 checkpoint）
- **Code**: MIT License，可自行在 ShuttleSet 上訓練
- **對本題用途**: 可作為 pretrain 架構基礎，在 ShuttleSet 上自行訓練後遷移

### 3.2 MuLMINet（CoachAI Challenge 2023 亞軍）
- **來源**: [arXiv 2307.08262](https://arxiv.org/abs/2307.08262) | [GitHub: stan5dard/IJCAI-CoachAI-Challenge-2023](https://github.com/stan5dard/IJCAI-CoachAI-Challenge-2023)
- **架構**: Multi-Layer Multi-Input Transformer + 加權損失函數
- **預訓練 checkpoint**: **未確認提供**（GitHub repo 有程式碼但無公開 checkpoint 連結）
- **License**: 論文 CC BY-SA 4.0；code 未明示
- **對本題用途**: 可複現訓練於 ShuttleSet22 上

### 3.3 RallyNet（ECML PKDD 2024）
- **來源**: [arXiv 2403.12406](https://arxiv.org/abs/2403.12406) | [GitHub: wywyWang/CoachAI-Projects/RallyNet](https://github.com/wywyWang/CoachAI-Projects/tree/main/RallyNet)
- **架構**: 離線模仿學習（Offline RL + Brownian Motion），預測球種 + 落點 + 球員移位
- **資料**: **已包含預處理好的 pkl 訓練/測試資料**（`Data/0/*.pkl`，state_dim=17, action_dim=5）
- **預訓練 checkpoint**: **無公開 checkpoint**；但 state 向量（含比分、位置、球種、落點）結構與本題最接近
- **License**: MIT（CoachAI-Projects repo）
- **對本題用途**: state/action 向量定義（dim=17/5）可直接參考作為特徵工程範本

### 3.4 小結：預訓練權重
**三個模型均無公開預訓練 checkpoint 可下載。** 可行路線是：在 ShuttleSet（GitHub 可直接取得）上自行訓練 ShuttleNet 或類似架構，再遷移到本題 finetune。

---

## 4. 授權與競賽合規摘要

| 資源 | License | 資料規模 | 欄位對應度 | 分類 |
|------|---------|----------|-----------|------|
| ShuttleSet (羽球) | MIT (code) + 隱式公開 (data) | 36,492 筆 | ★★★★★ | **可立即用** |
| ShuttleSet22 (羽球) | 未明示，需 Form 申請 | 33,612 筆 | ★★★★★ | **需申請** |
| Extended OpenTTGames | CC BY-NC-SA 4.0 | 1,457 筆 | ★☆☆☆☆ | **不可商業** |
| TTSwing | Creative Commons (Dryad) | IMU 感測 | ★☆☆☆☆ | 可下載，欄位不符 |
| OSAI TT Dataset | 受限（需申請 OSAI） | 10,517 shots | ★★★★☆ | **需申請，不確定** |
| P2ANet TT | 未公開 license | 139,075 段 | ★☆☆☆☆ | **不明確** |
| ShuttleNet (code) | MIT | — | — | **可立即用（code）** |
| RallyNet (code+pkl) | MIT | pkl 已附 | ★★★★☆ | **可立即用** |

---

## 5. 可行性排序 Top 3

### #1 ShuttleSet → Pretrain → 桌球 Finetune ★ 最推薦

**理由**: 唯一「可立即下載 + 欄位完全對應 + 資料量 36k 筆」的公開資源。

**接入方式**:
1. `git clone https://github.com/wywyWang/CoachAI-Projects` 後取 `ShuttleSet/set/` 目錄下的 CSV 檔
2. 欄位對映：`type` → actionId embedding；`landing_area` → pointId；`getpoint_player` → serverGetPoint；`roundscore_A/B` → 比分
3. 球種類別不同（羽球 18 類 vs 桌球 N 類），使用獨立 embedding table + Transformer；pretrain 學習 rally dynamics（比分趨勢、連擊模式）而非球種語義
4. Finetune：替換球種 vocab，凍結 Transformer 層，僅 finetune head + embedding
5. 預期增益：解決 train/test 球員不重疊問題（pretrain 學到的是 rally 結構而非球員風格）

**對接成本**: 中（需欄位轉換、vocab 替換；2-3 天）  
**預期增益**: 中~高（36k vs 15k 資料量，+140%）  
**合規風險**: 低（code MIT；data 公開於 GitHub；建議賽前向主辦確認）

### #2 ShuttleSet22 申請後 Pretrain ★★ 強化版

**理由**: 與 ShuttleSet 同構但含更多 2022 年比賽資料（33k 筆），且有官方 baseline（ShuttleNet + evaluation 腳本）可直接複用。

**接入方式**:
1. 填寫 Google Form（https://forms.gle/znfgo4Bvp3t9h8wk9）申請資料
2. 用 CoachAI-Challenge 官方 `generator.py` + `evaluation.py` 驗證 pretrain 效果
3. 遷移方式同 #1；額外優勢是 ShuttleSet22 task 定義（給前 4 拍預測後 n 拍）與本題一致

**對接成本**: 中（Form 申請可能需 1-2 週等待）  
**預期增益**: 中高  
**合規風險**: 低中（需 Form 審核，授權條款待確認）

### #3 RallyNet pkl 資料 → State-Action Feature Engineering ★ 工程捷徑

**理由**: RallyNet 已將 ShuttleSet 預處理為 state(dim=17) + action(dim=5) 的 pkl，state 向量包含「比分、球員位置、球位、對手動向、球員編號」，action 向量包含「球種、落點、移位」——可直接作為本題 feature engineering 的範本，甚至借用其資料 pipeline。

**接入方式**:
1. `git clone https://github.com/wywyWang/CoachAI-Projects`，取 `RallyNet/Data/0/*.pkl`
2. 解析 pkl 的 state/action 結構，對映到本題欄位（state_dim 17 的前幾維對應比分、位置等）
3. 用作 auxiliary training signal 或 feature template

**對接成本**: 低（pkl 直接可讀；1 天）  
**預期增益**: 低中（主要是特徵工程參考，非大量新資料）  
**合規風險**: 低（MIT License）

---

## 結論

**有無可立即用於本題的外部資料**：有，但僅限羽球領域。ShuttleSet（[GitHub](https://github.com/wywyWang/CoachAI-Projects/tree/main/ShuttleSet)）是目前唯一「可立即下載 + 欄位全對應（球種/落點/比分/得分方）+ 資料量足夠（36k 筆）」的公開資源，且結構與本題幾乎同構，可作為 pretrain 語料。**純桌球的 tabular 逐拍資料（含落點+比分）目前不存在可公開下載的版本**；OSAI 資料集最接近但需向第三方申請。

---

*Sources verified: GitHub API 直查 + README curl 查核 + arXiv 原文；所有 URL 均截至 2026-05-30 可存取。*
