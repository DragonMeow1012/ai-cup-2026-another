# 研究 agent 地面真相報告(2026-05-30)

> 由背景研究 agent 交叉查核 arXiv / GitHub README / 資料集頁 / 官網 產出。高可信。

## 1. 真桌球逐拍 tabular 資料 — 結論:實際上不存在可公開下載版

| 資料集 | 球種 | 落點 | 勝負 | 形式 | 取得 | 對應本題? |
|---|---|---|---|---|---|---|
| **P2A / P2ANet** | ✅14類 | ✅ | ✅ | 影片+JSON(非CSV) | email 索 key,已 deprecated | **唯一 schema 全對,但取得脆弱** |
| Extended OpenTTGames | ✅ | ❌ | 部分(結尾6類) | 影片+標註 | GitLab CC-BY-NC-SA | 無落點,太小(1457拍) |
| OpenTTGames / TTNet | ❌ | ❌ | ❌ | 影片(球彈/網事件) | CC-BY-NC-SA | CV 任務,無戰術語意 |
| TTStroke-21 | ✅20類 | ❌ | ❌ | 影片 | 需簽限制協議 | 只有球種 |
| TTSwing | 揮拍動力學 | ❌ | ❌ | IMU tabular | 公開 | 錯任務(=AI CUP 2025) |
| Setka TT (SCORE) | ❌ | ❌ | 場級勝者 | CSV 7851列 | 下載 | 無逐拍粒度 |
| MMTT | — | — | — | — | 查無此資料集 | 不存在 |

**ShuttleSet(羽球)**是唯一 schema 1:1 對映的乾淨 CSV(36492拍,`type`/`landing_area`/`getpoint_player`),
但使用者已明示羽球策略不可遷移 → 僅供**方法論**參考(rally-prefix encoder、特徵點子),非資料。

→ **外部資料路線確認死路。邊際:可平行 email 索 P2A key,但不阻塞、不寄望。**

## 2. 本場競賽 — 無任何公開解法/排行榜/0.45 紀錄

- 官方全名「基於時序資料之桌球戰術與結果預測競賽」AI CUP 2026 春季賽。
- 評分確認:action macroF1×0.4 + point(**9宮格**)macroF1×0.4 + serverGetPoint AUC×0.2。
- **rally_uid 已隨機洗牌**(官方明示數值連續≠回合順序)→ 不可當特徵(我本就沒用)。
- **2026/05/06 釋出全新 test_new(Private),官方明示舊 test serverGetPoint 有洩漏風險**。
  - 已本地驗證:609 未洩漏 = 24 個全新 match(340-363),與 1236 洩漏(舊 match 10-322)乾淨分離。
  - → 609 新 match 幾乎確定 = Private 計分集,純 player-exclusive 泛化。雙軌策略正確。
- **官方 baseline=0.28**(=前25%門檻)。研究判定 honest **0.33-0.40 已是強分**,0.45 屬未證實。
- AI CUP 2025(IMU 那場,非本題)冠軍最大教訓 = **player-grouped CV**(public/private gap<0.0003)
  → 驗證本線 honest-eval 方向正確;其 stack(LGBM+XGB+CatBoost+RF + 域特徵 + PCA)可參考。

## 3. 對「沒見過球員」的資料擴增 — 重點

- **player-grouped CV 不可妥協**(已做)。**adversarial validation** 找 shift 驅動特徵(可降權)。
- SMOTE 對 GBDT 常無效甚至有害(arXiv 2402.03819)→ **GBDT 用 class-weight/loss 校正勝過重採樣**。
- **prefix-expansion aug**(對每 rally 生成所有長度 1..k 前綴)= 最對齊 test(中位數2拍)的擴增
  → **我已內建於 build_train_xy**。
- macro-F1 對 prior shift 不變(arXiv 2311.17225)→ 估計 **test prior** 後 post-hoc 重加權/重門檻。
  TableShift(NeurIPS23):跨 15 任務**無 DA 方法穩定勝過調好的 GBDT** → 別過度工程,專注 GBDT+grouped CV+校準。

## 4. 極長尾 macro-F1(稀有類 F1≈0)

- **decoupling(cRT/τ-normalized)**(Kang ICLR20):特徵用 instance-balanced 學,**只重訓 classifier**
  用 class-balanced。長尾單一最高 ROI。
- **logit adjustment**(Menon ICLR21):logit += τ·log(prior),對 balanced error Bayes 最優;prior 可換**估計 test prior**。
- **兩階段粗→細 / hierarchical**:19球種/9落點有自然階層;LSHTC4 冠軍靠「預測 label 的文件」翻轉方向追 per-class recall。
- **per-class threshold(grouped-OOF)+ min-precision guard**:最可靠 macro-F1 槓桿,但稀有/弱訊號時
  naive 會塌成全正 → 需 min-precision 守門 + 先 calibration。
- 結論:**GBDT + class-weight + logit-adjust(post-hoc)+ 校準後門檻** 是務實組合。

## 對本線的綜合啟示
1. 只信 player-grouped CV(已做);adversarial validation 找 shift 特徵。
2. prefix-expansion aug(已做)是最對齊 test 的擴增。
3. **logit-adjust 用估計 test prior + grouped-OOF 校準門檻(min-precision guard)** = 稀有類分數所在(未試)。
4. **別追外部 TT 資料**(不存在乾淨版)。
5. 確認對 test_new 計分、洩漏路徑不入訓練(已做)。

> 註:GitHub *code* 搜尋需 auth token(本環境無),"無公開 repo" 僅 web 搜尋佐證(強但非窮盡)。
> §1/§2 資料與競賽事實已對主要頁面查核,高可信。
