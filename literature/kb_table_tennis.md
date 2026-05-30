# 桌球領域知識庫 — 逐拍預測 ML 特徵工程參考

> 建立時間：2026-05-30  
> 用途：2026 AI CUP 桌球逐拍預測賽題，針對 actionId / pointId / serverGetPoint 三個目標的特徵設計參考。

---

## 1. 前三拍戰術結構

### 1.1 統計骨幹

elite 男子比賽分析顯示，rally 的結束時機分佈如下 [[Interactive Three-Phase Structure, PMC8884874]](https://pmc.ncbi.nlm.nih.gov/articles/PMC8884874/)：

| Phase | 定義 | 佔所有 rally 結束的比例 |
|-------|------|------------------------|
| Phase 1（限制期）| 發球 + 接發控制，以下旋/側旋為主 | 7.1% |
| Phase 2（初攻期）| 第一次搶攻與防守，以上旋為主 | **63.6%** |
| Phase 3（上旋交換）| 持續對拉 | 30.0% |

另一個框架（Enhanced First Offensive Shot, EFOS）把 rally 分為三段 [[EFOS Model, PMC12131581]](https://pmc.ncbi.nlm.nih.gov/articles/PMC12131581/)：
- 進攻前期（pre-offensive）：9.5%
- 初攻期（initial-offensive）：**70.6%**
- 終攻期（final-offensive）：19.9%

綜合統計 [[Newgy/Samson Dubina]](https://www.newgy.com/blogs/news/table-tennis-rally-statistics-samson-dubina)：
- 12% 的點分：發球直接得失分（第 1 拍）
- 18%：第 2 拍（接發失誤）
- **26%：第 3 拍**（發球方第三板搶攻）
- **56% 的點分在第 3 拍以內結束**

### 1.2 前三拍結構解析

```
發球方（Server）      接發方（Receiver）      發球方
   第1拍               第2拍                  第3拍
  (serve)           (receive)             (3rd ball attack)
    |                   |                      |
  旋轉/長短             被迫搓/擰/擺短          搶拉/殺球
  決定接發選項          回球品質               決定多數得分
```

**為何前三拍如此決定性？**
1. 發球方透過旋轉與落點**限制接發球選項**，誘使接發回到預期位置。
2. 接發的品質（長短、旋轉、落點）直接決定第三板是否可攻。
3. Phase 2 的 Server counterattack 勝率達 **48.7%**，而 Receiver initial attack 僅 **12.0%**，顯示搶先攻的巨大優勢 [[PMC8884874]](https://pmc.ncbi.nlm.nih.gov/articles/PMC8884874/)。

### 1.3 主要第三板策略 [[PingSunday]](https://pingsunday.com/strategy-win-table-tennis-serve-attack/)

- **下旋短球發球 → 等對手搓回 → 拉球（Loop）**：最常見的第三板模式
- **側旋發球 → 控制回球偏向反手 → 正手搶攻**：以台內偏斜限制接發
- **不轉（無旋）發球 → 誘對手網 → 快帶或殺球**

---

## 2. 球種（技術動作）分類學

### 2.1 球種分類表

| 球種（中文）| 英文 | 主要旋轉 | 使用情境 | 常接在什麼球之後 | 常導向什麼落點/後續 |
|-----------|------|---------|---------|---------------|-------------------|
| 發球 | Serve | 各種 | 每 rally 起始，第1拍 | — | 對手被限制搓/擰/推 |
| 搓球 | Push | 下旋（Backspin） | 台內短球控制、回應下旋 | 短球、下旋發球 | 短球、台內、角落 |
| 擺短 | Drop/Short push | 輕下旋 | 控制節奏、誘對手台內 | 短球發球、搓球 | 極短，僅到對方半場前段 |
| 挑打/台內撥 | Flick/Flip | 上旋 | 主動接短球、破短球 | 短球（尤其短下旋發球） | 中長、斜線角落 |
| 擰拉（香蕉球）| Banana Flick | 上旋+側旋 | 反手台內主動接發 | 短球（含下旋） | 斜線，常打正手側 |
| 拉球（弧圈）| Loop/Topspin | 強上旋 | 起板攻擊（慢弧圈）或主動攻擊 | 下旋球（起板）、上旋對拉 | 長球、大角度或追身 |
| 快攻（扣殺）| Drive/Smash | 上旋（強、平） | 高品質上旋球機會球 | 上旋對拉、對方弱回球 | 直線大角度，速度快 |
| 撥球 | Block/Counter | 借力上旋 | 近台防禦，借力 | 對方強力上旋 | 各方向，短 |
| 推球 | Push block | 輕下旋/無旋 | 保守控制，反手常見 | 上旋、快攻 | 中長，反手斜線 |
| 擋球 | Chop block | 下旋 | 台內防禦，製造變化 | 上旋進攻球 | 短或中長 |
| 削球 | Chop/Cut | 強下旋 | 防守型、遠台 | 上旋攻擊 | 長，基線附近 |
| 放高球 | Lob | 弱上旋 | 救球，遠台 | 對方強攻角落 | 高弧長球 |

資料來源：[[Racketinsiders]](https://racketinsiders.com/shots-in-table-tennis-key-tips-and-techniques-explained/)，[[Megaspin Advanced Techniques]](https://www.megaspin.net/info/advanced.asp)，[[Glossary of table tennis, Wikipedia]](https://en.wikipedia.org/wiki/Glossary_of_table_tennis)

### 2.2 球種轉移直覺（Transition Matrix 概念）

以下為「上一拍球種 → 下一拍最可能球種」的定性描述：

| 上一拍（己方） | 下一拍（對手最可能） | 說明 |
|-------------|-----------------|------|
| 下旋短球發球 | 搓球 / 擺短 / 擰拉 | 被迫台內控制；若功力強則擰拉 |
| 側旋發球 | 搓球（偏向） / 推 | 側旋使對手方向被限制 |
| 搓球（下旋）| 拉球 / 搓球 | 下旋可再搓或被對手拉起 |
| 擰拉 / 挑打（上旋）| 撥球 / 推 / 快攻 | 對手借力或主動對拉 |
| 拉球（弧圈）| 撥球 / 對拉 / 擋 | 上旋換上旋 |
| 快攻（高速上旋）| 撥球 / 失誤 | 時間極短，易失誤 |
| 削球（強下旋）| 拉球（起板）| 攻方強迫起板 |
| 放高球 | 殺球（扣殺）| 機會球，對手幾乎必殺 |

---

## 3. 旋轉與落點、球種的關聯

### 3.1 旋轉物理效應

[[Table Tennis Teacher - Spin Guide]](https://tabletennisteacher.com/spin-the-ultimate-guide/)，[[Allabouttabletennis Spin]](https://www.allabouttabletennis.com/table-tennis-techniques-spin.html)：

| 旋轉類型 | 碰到球拍後的效應 | 對手被迫的應對 | 限制效果 |
|---------|--------------|-------------|---------|
| 上旋（Topspin）| 球拍反彈向上 | 關閉拍面角度；用撥、對拉、擋 | 選擇相對多，但需快速決策 |
| 下旋（Backspin）| 球拍反彈向下→入網 | 開拍面向上刷（搓）或強力弧圈起板 | **強制選擇搓或起板**，幾乎無中間選項 |
| 側旋（Sidespin）| 橫向偏轉 | 拍面必須朝反方向補償 | 強制預設方向，減少落點自由度 |
| 上旋＋側旋 | 前衝＋橫偏 | 組合補償，難度最高 | 雙重限制 |
| 下旋＋側旋 | 沉球＋橫偏 | 最難識別，偽裝效果強 | 服務最強旋轉型態 |

### 3.2 旋轉→落點分佈傾向

- **短下旋發球**：對手搓回多落在前半台（short zone），長球被搶攻。
- **長側旋發球**：回球依旋轉方向偏轉，出現特定角度落點（可從 spinId 推測）。
- **強弧圈**：對手被迫使用借力回球（block），落點偏中短，主動回長球難度大。

---

## 4. 落點戰術

### 4.1 九宮格落點分區

研究 [[PMC9741712]](https://pmc.ncbi.nlm.nih.gov/articles/PMC9741712/) 使用九個落點區：

```
        正手側        中間          反手側
短球 |  SF (1)  |  SM (2)  |  SB (3)  |
中球 |  HLF(4)  |  HLM(5)  |  HLB(6)  |
長球 |  LF (7)  |  LM (8)  |  LB (9)  |
```

SF=Short Forehand, SM=Short Middle, SB=Short Backhand  
HLF=Half-Long Forehand... LF=Long Forehand... LB=Long Backhand

### 4.2 落點戰術原則

[[Protabletennis - Tactical Thinking]](https://protabletennis.net/content/tactical-table-tennis-thinking)，[[Tabletenniscoach.me.uk]](https://www.tabletenniscoach.me.uk/improve-placement-attacks/)：

1. **追身（Elbow/Body attack）**：打對手「正反拍切換點」（右手持拍者的右腰附近），迫使對手決策失誤。最有效的 Phase 2 攻擊落點。

2. **大角度（Wide angle）**：靠邊線強迫對手大幅移動，打開另一側空間。

3. **長短結合**：一個短球拉出位→下一拍打長球到空檔。男子 elite 數據顯示，比賽末段 forehand short 落點比例上升（初段：中長球多，末段：短球變多）[[PMC8559869]](https://pmc.ncbi.nlm.nih.gov/articles/PMC8559869/)。

4. **連打長反手**（Long Backhand）：研究發現，當攻方持續打長反手，對手若選擇防守（而非反攻），發球方得分率顯著提升 [[PMC9741712]](https://pmc.ncbi.nlm.nih.gov/articles/PMC9741712/)。

### 4.3 落點與得分的關係

Phase 2 中各戰術的得分率 (0–1 scale) [[PMC9741712]](https://pmc.ncbi.nlm.nih.gov/articles/PMC9741712/)：
- 最高效戰術得分率：**0.531 / 0.523 / 0.509**
- 第三拍（Server 側）得分率：**0.219**（最高單拍得分率）
- 第五拍：**0.114**
- 第二拍（Receiver）：**0.203**

---

## 5. 得分結構：哪些拍序讓發球方得/失分？

### 5.1 Phase-level 得分機率

| 狀態 | 勝率 |
|------|------|
| Phase 2：Server 搶攻成功 | 48.7% |
| Phase 2：Server 防守（對手先攻）| 20.3% |
| Phase 2：Receiver 先攻 | 12.0% |
| Phase 3：Receiver 先攻後，對手防守 | 72.7% |
| Phase 3：Receiver 先攻後，對手反攻 | 60.7% |

來源 [[PMC8884874]](https://pmc.ncbi.nlm.nih.gov/articles/PMC8884874/)

**關鍵洞察**：誰先攻擊，誰的勝率顯著較高。接發方若能在 Phase 2 先起手攻擊，Phase 3 勝率達 60–72%。

### 5.2 男子 vs. 女子比賽結構差異

[[Frontiers Sex Differences Serve-Return]](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2023.1243135/full)，[[Protabletennis Men vs Women]](https://protabletennis.net/content/differences-men%E2%80%99s-and-women%E2%80%99s-game)：

| 特性 | 男子 | 女子 |
|-----|------|------|
| 平均 rally 長度 | **4.73 拍** | **5.79 拍** |
| 旋轉強度 | 強上旋、強下旋 | 較弱，平打居多 |
| 接發技術 | 擰拉 (flip) 20.7%，上旋 19.0% | 擰拉 8.6%，推 67.2% |
| 發球落點 | 集中近網（Zone 1-2）30.1% | 集中底線（Zone 5）21.8% |
| 主要戰術 | 上旋對打為主 | 速度控制、短球變化 |
| Topspin as 上旋弧圈比例 | 57-60% | 較低 |
| 反手使用 | 增加趨勢（1970-2021）| 早已頻繁 |

[[Samson Dubina Rally Stats]](https://www.newgy.com/blogs/news/table-tennis-rally-statistics-samson-dubina)：56% 點分在第 3 拍以內，男子比女子更傾向快速結束。

### 5.3 Rally 長度與 serverGetPoint

- 短 rally（1-3 拍）：發球方若先攻 → 得分率高
- 中 rally（4-7 拍）：第一攻方的延伸；防守方努力搶回主動
- 長 rally（8+ 拍）：雙方進入 Phase 3 上旋交換，得分不確定性增加

---

## 6. 站位 / 正反拍 / 步法對下一拍的影響

### 6.1 站位（positionId）

[[Table Tennis Footwork Guide]](https://tabletennisteacher.com/footwork/)，[[Biomechanics of Table Tennis]](https://encyclopedia.pub/entry/1592)：

- **近台（正面）**：適合 block、快撥、撥球；前衝上旋球能借力
- **中台**：拉球、弧圈最佳距離，有時間調整
- **遠台**：削球、放高球；前衝上旋難以回擊

站位越近台 → 反應時間短 → 傾向 block / 撥 / 快攻；  
站位越遠台 → 傾向 loop / 削球。

### 6.2 正反拍（handId）

- **正手（FH）**：力量大、旋轉強；適合主動攻擊球（Loop、Smash）
- **反手（BH）**：現代打法反手也強；擰拉（banana）是反手台內主動技術
- **正反拍選擇受站位與來球位置影響**：切換點（Crossover Point）在右腰附近（右手持拍）
- 研究顯示男子 backhand 比例持續上升（1970→2021）[[PMC10690506]](https://pmc.ncbi.nlm.nih.gov/articles/PMC10690506/)

### 6.3 步法對下一拍的連鎖效應

- **側步（Side step）**：用於橫向移動接角度球，常見於 Phase 3 對拉
- **交叉步（Crossover）**：大幅移位後正手攻，常在反手→正手大範圍跑位後出現
- 移位後的「回位」需求影響下一拍：大跑位之後傾向打**直線**（縮短移動距離），而非再打斜線

---

## 7. 領域知識 → 特徵 / 建模 對照表

| # | 領域知識 | 具體特徵設計 | 建模假設 / 應用 | 影響目標 |
|---|---------|------------|--------------|---------|
| 1 | **56% 點分在第 3 拍以內結束** | `strikeNumber`（拍號）本身即強特徵；`is_early_phase = strikeNumber <= 3` | 分段建模：前 3 拍 vs 後 4+ 拍 | serverGetPoint, actionId |
| 2 | **下旋發球 → 對手多搓 / 擰拉** | `prev_spinId × prev_actionId` 交互特徵；`is_serve_backspin` flag | 限制 actionId 候選集（若 spinId=下旋 且 strikeNumber=2，則 actionId 極可能是搓/擰/擺短） | actionId |
| 3 | **前一拍上旋 → 對手撥/對拉** | `prev_spin_is_top → next_action_block_or_loop` prior | Conditional 分布建模；用 spinId 對 actionId 做 conditional softmax | actionId |
| 4 | **追身（elbow）落點最有效** | `pointId_is_body`（中間落點 flag）；`pointId_zone = {short/middle/long} × {FH/mid/BH}` | Middle 落點 → 對手失誤率高 → serverGetPoint 正相關 | pointId, serverGetPoint |
| 5 | **Phase 2 Server 先攻 = 48.7% 勝率** | `server_attacked_first`（第 3 拍是否為攻擊性球種）；`first_attack_side = server/receiver` | 若第 3 拍 = loop/smash/flip → serverGetPoint 上調 prior | serverGetPoint |
| 6 | **男子 rally 短（4.73），女子長（5.79）** | `sex × strikeNumber` 交互；`sex_is_male` flag | 男子：在高 strikeNumber 時 serverGetPoint 不確定性更低；女子：更長 rally 預測需更多步驟特徵 | serverGetPoint |
| 7 | **男子多擰拉（20.7%）vs 女子多搓（67.2%）** | `sex × prev_action × strikeNumber` 三交互；性別條件分佈 | 在 strikeNumber=2（接發）時，依 sex 給不同 actionId 先驗 | actionId |
| 8 | **男子近網發球多，女子底線發球多** | `sex × serve_length`（若 strikeId=1）；`serve_zone = short/long` | 用 sex 預測發球類型，再推接發選擇 | actionId (receive), pointId |
| 9 | **側旋使對手落點方向被限制** | `prev_spinId_sidespin → restricted_pointId_region` | 若上一拍是側旋，pointId 可能偏向特定半場 | pointId |
| 10 | **連打長反手 → 對手傾向防守 → 得分率高** | `consecutive_LB_count`（連續長反手落點計數）；`prev_3_point_zone` rolling stats | 連打長反手時，serverGetPoint 上調 | serverGetPoint |
| 11 | **放高球 → 幾乎必被殺球** | `prev_action_is_lob → next_action_smash_prob ≈ 0.9` | 硬規則/強先驗：若上一拍=放高球，actionId 分佈幾乎確定 | actionId |
| 12 | **削球 → 對手弧圈起板** | `prev_action_is_chop → next_action_loop_prob_high` | Conditional prior：削球後對手 actionId 為 loop | actionId |
| 13 | **Phase 3：先攻方若對手防守，勝率 72.7%** | `attack_side × phase × opponent_action_type`（攻防標記）| 在 strikeNumber >= 6 時，若對手上一拍=防守球種，serverGetPoint 加成 | serverGetPoint |
| 14 | **Topspin dominant（57-60% of shots）** | `loop_ratio = count(topspin) / total_strokes` 於 rally 前綴中 | 弧圈比例高的 rally → 男子快速結束傾向更強 | serverGetPoint |
| 15 | **正手比反手力量大** | `handId × actionId`：正手 smash/loop 更可能；反手 block/push 較多 | 正手 + 攻擊球種 → serverGetPoint 正相關 | actionId, serverGetPoint |
| 16 | **Markov 三拍戰術單元** | `prev2_action + prev1_action → next_action` 二階轉移特徵；`(prev2, prev1, curr)` n-gram 嵌入 | 用 2-gram / 3-gram of (spinId, actionId, pointId) 做序列嵌入或頻次特徵 | actionId, pointId |
| 17 | **比賽末段短球增多** | `score_diff` (scoreSelf - scoreOther)；`is_deuce`；`score_phase = early/mid/late` | 在高壓分局勢（score >= 8）時，落點分佈改變 | pointId |
| 18 | **大跑位後傾向直線回球** | `prev_pointId_extreme_angle → next_pointId_straight_line_prior` | 若上一拍是大角度，下一拍 pointId 偏直線（較小移動量）| pointId |
| 19 | **錯誤率 > 直接得分率（most points = opponent errors）** | `error_prone_action = {chop, lob, wild angle}`；`opponent_action_risk_score` | 高難度動作（削球、放高球）→ 對手 serverGetPoint 機率降低 | serverGetPoint |
| 20 | **球員 ID 個人風格** | `gamePlayerId / OtherId` embedding；`player_style = {offensive/defensive/all-round}` | 球員特定的 actionId 分佈先驗；ELO 差距影響 serverGetPoint | 全部 |

---

## 8. 建模策略摘要

### 8.1 Short Prefix（1-2 拍）時的處理

- 前綴只有發球（strikeNumber=1）：
  - 依 `spinId` + `pointId`（發球落點）+ `sex` 預測接發 `actionId`
  - 依 `strikeId=serve` + `sex` 預測 `serverGetPoint` 的先驗
- 前綴到接發（strikeNumber=2）：
  - 加入接發 `actionId` + `handId` 推測第三板意圖
  - Phase 2 勝率先驗（發球方 48.7% vs 接發方 12.0%）

### 8.2 序列特徵設計建議

```python
# 關鍵交互特徵
features = [
    "strikeNumber",                    # 拍號
    "strikeId",                        # 發/接/第三板後
    "sex",
    "spinId",                          # 旋轉
    "actionId_prev",                   # 上一拍球種
    "actionId_prev2",                  # 上上拍球種
    "pointId_prev",                    # 上一拍落點
    "handId",                          # 正/反拍
    "positionId",                      # 站位
    "spinId × actionId_prev",          # 旋轉×球種交互
    "sex × strikeNumber",              # 性別×拍號
    "sex × actionId_prev",             # 性別×球種
    "point_zone_prev",                 # 落點區域化（short/mid/long × FH/mid/BH）
    "is_early_phase",                  # 第3拍以內 flag
    "scoreSelf - scoreOther",          # 比分差
    "action_ngram_2",                  # (prev2, prev1) action bigram
]
```

### 8.3 三目標建模順序建議

1. **actionId**（下一拍球種）：受 `spinId_prev`、`actionId_prev`、`sex`、`strikeNumber` 影響最大；用 conditional distribution per spin×strike 作先驗。
2. **pointId**（下一拍落點）：在 actionId 預測後可做 joint 或 chain prediction；受 actionId、positionId、handId 影響；side spin 限制方向。
3. **serverGetPoint**：aggregation level（整個 rally）；用 `first_attack_side`、`sex`、`strikeNumber_at_prefix`、`action_quality_proxy` 作二元分類特徵。

---

## 參考來源

| 主題 | 來源 |
|------|------|
| 前三拍三階段結構與統計 | [Interactive Three-Phase Structure for Table Tennis (PMC8884874)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8884874/) |
| EFOS 模型與性別差異 | [Enhanced First Offensive Shot Model (PMC12131581)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12131581/) |
| 落點戰術與得分率 | [Visible Analysis of Tactical Benefit (PMC9741712)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9741712/) |
| 性別與發球/接發差異 | [Frontiers: Sex Differences in Serve-Return](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2023.1243135/full) |
| Elite 男子 1970-2021 技戰術趨勢 | [PMC10690506](https://pmc.ncbi.nlm.nih.gov/articles/PMC10690506/) |
| 男女打法差異（旋轉、站位、風格）| [Protabletennis - Men vs Women](https://protabletennis.net/content/differences-men%E2%80%99s-and-women%E2%80%99s-game) |
| 旋轉對球路的制約 | [Table Tennis Teacher Spin Guide](https://tabletennisteacher.com/spin-the-ultimate-guide/) |
| Rally 統計（56% 在第3拍內結束）| [Newgy - Samson Dubina Rally Statistics](https://www.newgy.com/blogs/news/table-tennis-rally-statistics-samson-dubina) |
| 第三板攻擊戰術 | [PingSunday Third Ball Attack](https://pingsunday.com/third-ball-attack-table-tennis/) |
| Markov 轉移模型 | [Markov Chain Model of Elite Table Tennis (SAGE Journals)](https://journals.sagepub.com/doi/10.1260/1747-9541.5.2.205) |
| 戰術落點原則 | [Protabletennis - Tactical Thinking](https://protabletennis.net/content/tactical-table-tennis-thinking) |
| 比賽末段落點變化 | [Shot Characteristics by Match Period (PMC8559869)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8559869/) |
| 步法與站位 | [Table Tennis Footwork Guide](https://tabletennisteacher.com/footwork/) |
| 香蕉球擰拉技術 | [Banana Flick Guide](https://tabletennistop.com/banana-flick-in-table-tennis/) |
| 接發戰術 | [Allabouttabletennis - Return Tactics](https://www.allabouttabletennis.com/tactics-in-table-tennis.html) |
