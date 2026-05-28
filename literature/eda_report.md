# 2026 AI CUP 桌球逐拍預測 - 深度 EDA 報告

> 資料: `dataset/train.csv` (84,707 列, 14,995 rallies) + `dataset/test_new.csv` (5,668 列, 1,845 rallies)
> 任務: action(19 類, macro-F1, 0.4) + point(10 類, macro-F1, 0.4) + serverGetPoint(rally 二分類, AUC, 0.2)

---

## 0. 資料結構先釐清 (最重要 — 不釐清會錯估整個 baseline)

### 0.1 train 每 rally 多了一行「rally 結束標記」(padding row)

直接看 train rally_uid=1 (15 拍)、rally_uid=2 (4 拍)、rally_uid=3 (7 拍)：

```
rally_uid=1, sn=15 (末位): handId=0, strengthId=0, spinId=0, pointId=0, actionId=0, strikeId=4
rally_uid=2, sn=4  (末位): handId=2, strengthId=2, spinId=0, pointId=0, actionId=0, strikeId=4
rally_uid=3, sn=7  (末位): handId=1, strengthId=3, spinId=3, pointId=0, actionId=0, strikeId=4
```

末位列各欄位 ==0 的比例：

| 欄位         | 比例    |
|--------------|---------|
| pointId      | 99.99%  |
| positionId   | 90.24%  |
| spinId       | 19.87%  |
| strengthId   | 19.61%  |
| actionId     | 13.64%  |
| handId       |  7.49%  |
| strikeId     |  0.00%  |

**結論**：train 每 rally 最後一行是「下一拍 ground-truth 留白行」(對應 PDF 簡報「回合結束 → player2 擊球, actionId=0」那行)。它**不是真正的擊球**, 但部分欄位 (handId/strengthId/spinId) 還是常常被填入「對手如果要打應該會怎麼打」的部分屬性，所以 0 比例沒到 100%。

→ **任何 statistics 都必須先 `filter(strikeNumber != max_strikeNumber_per_rally)` 才不會被污染**。
→ Train **有效拍數 = row count - 1**：mean=4.65, median=4, p95=12, max=51。
→ Test 的最後一行**不是**結束標記 (pointId=0 比例僅 0.60%)，test 全部 1,845 rallies 起始 strikeNumber=1 且連續, 它就是「歷史 n-1 拍」(注釋與題目一致)。

### 0.2 strikeId / strikeNumber / positionId 的精確對應

```
strikeNumber=1 → strikeId=1 (發球)         positionId 有意義 (1=右半,3=左半,0/2=其他站位)
strikeNumber=2 → strikeId=2 (接發球)       positionId 有意義 (接發站位)
strikeNumber>=3 → strikeId=4 (對拉/中段)  positionId == 0 (100%, 無意義)
```

**strikeId 缺 3 不是 bug**，是定義：{1=發球, 2=接發, 4=之後所有拍}。所以 strikeId 其實只有 3 個有效值。

### 0.3 actionId 受 strikeId 強烈分群 (這是模型必須學的硬規則)

valid 內 actionId by strikeId 完整分布：

| strikeId | actionId 出現的值 | 解釋 |
|----------|-------------------|------|
| 1 (發球)   | {0, 15, 16, 17, 18}                              | 發球種類 — **15/16/17/18 只在 strikeId=1 出現** |
| 2 (接發)   | {1, 3, 4, 6, 7, 8, 9, 10, 11, 12} (極少 15)       | 接發拍法 — **沒有 2, 5, 13, 14** |
| 4 (中段)   | {1..14, 排除 0} (沒有 15/16/17/18)               | 所有非發球拍法 |

→ 模型只要看 `strikeId`，actionId 的可選 class 已經砍掉 1/3。**Baseline LSTM 沒做這個 masking 是浪費**。

---

## A. 序列長度偏移 (極嚴重)

### A.1 train vs test rally 長度分布

| 桶 (k 拍)    | train_effective % | test %  |
|--------------|-------------------|---------|
| **1**          | **12.46%**          | **27.53%**  |
| **2**          | **17.24%**          | **25.75%**  |
| **3**          | **20.21%**          | **16.69%**  |
| 4            | 12.89%            | 10.14%  |
| 5            | 10.66%            |  7.43%  |
| 6            |  6.50%            |  4.12%  |
| 7-9          | 11.74%            |  5.78%  |
| 10-14        |  5.96%            |  2.11%  |
| >=15         |  3.23%            |  0.65%  |

| 統計     | train_effective | test  |
|----------|-----------------|-------|
| mean     | 4.65            | 3.07  |
| median   | 4               | 2     |
| p95      | 12              | 7     |
| max      | 51              | 24    |

**關鍵發現**:
- **test 有 27.53% 的 rally 只有 1 拍可見 (只看到發球)**。
- **test cumulative: k<=1 → 27.53%, k<=2 → 53.28%, k<=3 → 69.97%**。將近 70% 的 test rally 只能看到前 3 拍以下。
- train 對應比例: k<=1 → 12.46%, k<=2 → 29.70%, k<=3 → 49.91%。
- **test 比 train 短一半**，這是測試集最大的分布偏移。

### A.2 不同位置的 next-stroke 可預測難度 (entropy)

對 train 每個 `(rally, known_len=k)` 建一個 next-stroke 樣本，統計第 k+1 拍的 entropy：

| k (known 拍數) | n      | H(actionId_next) | majority class A | majority A % | H(pointId_next) | majority class P | majority P % |
|---------------|--------|-----------------:|:----------------:|-------------:|----------------:|:----------------:|-------------:|
| 1             | 13126  | 1.812            | **10** (推/搓)   | 35.98%       | 1.955           | 9                | 28.05%       |
| 2             | 10541  | 2.085            | **1** (擋)       | 34.10%       | 1.764           | 9                | 32.16%       |
| 3             |  7511  | 2.143            | 1                | 23.29%       | 1.708           | 9                | 31.38%       |
| 4             |  5578  | 2.121            | 1                | 26.62%       | 1.681           | 9                | 32.00%       |
| 5             |  3980  | 2.138            | 1                | 22.01%       | 1.678           | 9                | 30.30%       |
| 6             |  3006  | 2.150            | 1                | 24.48%       | 1.703           | 9                | 30.04%       |
| 7             |  2213  | 2.194            | 1                | 19.97%       | 1.746           | 9                | 28.83%       |
| 全部混合      | 54717  | 2.267            | 1                | 23.23%       | 1.829           | 9                | 29.37%       |

**結論**:
1. **k=1 (預測第 2 拍 = 接發拍)** 反而比 k>=2 容易：H 低、majority 35.98%。因為「接發只能從少數打法挑」。
2. **k=2 之後 entropy 飆到 ~2.1 (theoretical max=2.94)** — rally 中段 actionId 變化很多。
3. pointId entropy 更穩定，全段 ~1.7–1.8 (max=2.30)，**pointId 比 actionId 好預測**。

### A.3 截斷模擬 baseline

對每個 known_len k 取 train 自身的 majority class 當預測，在 train 內 80/20 split 驗證 macro-F1：

| Predictor                                    | actionId macro-F1 | pointId macro-F1 |
|----------------------------------------------|-------------------|------------------|
| global majority (always class 1 / class 9)   | 0.0198            | 0.0454           |
| per-k majority                               | 0.0435            | 0.0572           |
| lookup `(strikeNumber, action, point)`       | 0.1635            | -                |
| lookup `(strikeNumber, action, point, spin)` | 0.1874            | -                |
| lookup `(handId_next, action, point, spin)`  | -                 | 0.1559           |

→ **單純 majority baseline 在 macro-F1 上幾乎沒分 (~0.02)**, 條件 lookup 已能拿到 0.18。也就是 baseline LSTM 起碼要打贏 0.18 才有意義。

---

## B. 標籤洩漏與條件相關

### B.1 `serverGetPoint` 在 rally 內 100% 是常數 (rally-level label)

```
train.groupby("rally_uid").serverGetPoint.nunique() → 全部 14995 個 rally 都 = 1 唯一值
```

整體 sgp=1 比例 = 54.99%, sgp=0 = 45.01%。

### B.2 serverGetPoint **99.88% 可由 valid 末位拍打球者推出** (近完全洩漏)

定義 `last_is_server = (valid 末位拍 gamePlayerId == rally 第一拍 gamePlayerId)`，與 sgp 的 cross tab：

```
sgp:               0      1
last_is_server=0  6737    6     ← 對手打了最後一拍 → server 得分 (對手失誤)
last_is_server=1    12  8240   ← server 自己打了最後一拍 → server 得分 (對手沒接住)
```

**規則: `sgp == last_is_server`, accuracy = 99.88% (14977/14995)**

物理意義：valid 已剔除「結束標記」行 → valid 末位拍是最後一個實際擊球動作 → 對手沒接到 → 打這拍的人就是贏家。

**但是！這個規則對 test 沒用**，因為 test 是「歷史 n-1 拍, rally 還會繼續」, test 的 known last 不是真正的「贏球拍」。實際 test 中 known last is server 比例只有 56.75%, server win rate 54.99% — 兩者接近但不等於 sgp 真實規則。

→ **對 sgp 預測, test 不能用此洩漏規則**, 必須走「整個 sequence 風格 + player skill」路線。

### B.3 (scoreSelf, scoreOther) 跨 rally 單調性

- 同 (match, numberGame) 內相鄰 rally 的 (scoreSelf+scoreOther) 差 **89.6% = 1** (13436/14995)。少數差 >1 是因為視角切換 (scoreSelf 在不同 player 視角下是不同數字)。
- 同 rally 內 (scoreSelf, scoreOther) 唯一組合數: 20.34% rally 只有 1 種組合, 79.66% 有 2 種 (視角交替時數值對調)。
- **score 不能用來直接推 sgp** (因為 score 是 rally 開始前的, sgp 是 rally 結束結果)。但可作為「比賽進入緊張階段 → server 失誤率升高」的 feature。

### B.4 序列末位 vs 非末位 actionId 分布差異 (極大)

在 valid 內 (剔除結束標記)，比較「rally 真正最後一拍」 vs 「中間拍」的 actionId/pointId 分布：

| actionId | last %  | non-last % | diff    | 解讀 |
|----------|---------|------------|---------|------|
| **1**     | 26.70%  | 15.92%     | +10.78  | 「擋」是常見得分/失誤拍 |
| 2        | 10.55%  |  5.56%     |  +4.99  |     |
| 3        |  5.73%  |  1.47%     |  +4.26  | 「殺球」末位佔比高 |
| **10**   |  8.34%  | 16.87%     |  -8.52  | 「推」是中段拍 |
| **15**   |  6.96%  | 13.74%     |  -6.78  | 發球只在第一拍, 末位幾乎不出現 |
| 12       |  3.15%  |  6.53%     |  -3.38  |     |

| pointId | last %  | non-last % | diff    |
|---------|---------|------------|---------|
| **7**   | 22.34%  | 11.26%     | +11.08  | 「右底線深區」末位高 |
| **9**   | 32.47%  | 23.76%     |  +8.71  | 「中後場深區」末位高 (殺球落點) |
| 5       |  9.04%  | 14.65%     |  -5.60  |     |
| 2       |  3.15%  |  8.17%     |  -5.01  |     |
| 6       |  4.90%  |  9.45%     |  -4.55  |     |

**結論**:
1. **next-stroke prediction 的 label 分布 ≠ valid 全體分布**。從 next-stroke 樣本看，actionId 15-18 (發球) 出現次數 **僅 1, 0, 0, 0** (因為要預測「之後」的拍，下一拍永遠不是發球)。
2. **next-stroke actionId 真正可能的 class 只有 0..14 共 15 個** (15/16/17/18 永遠不出現)；強制讓模型用 19 classes 是浪費，但 macro-F1 會把這些 0-support 類別納入分母嗎？取決於 `labels=` 參數 — baseline LSTM 用 `labels=range(19)` 會被 0 拖累。

---

## C. 條件互資訊 (告訴你哪些 feature 最有用)

對 `actionId_next` (H=2.267)：

| 特徵 / 條件                               | MI (nats) | % of H(Y) |
|--------------------------------------------|-----------|-----------|
| 當前 actionId                              | 0.594     | 26.18%    |
| 當前 spinId                                | 0.378     | 16.69%    |
| 當前 pointId                               | 0.308     | 13.58%    |
| 當前 strikeId                              | 0.189     |  8.35%    |
| 下一拍 strikeId (= 是否接發)               | 0.166     |  7.31%    |
| 當前 handId                                | 0.046     |  2.02%    |
| `(strikeId, actionId)`                     | 0.614     | 27.08%    |
| `(strikeId_next, actionId, pointId)`        | 0.749     | 33.05%    |
| `(strikeId_next, actionId, pointId, spinId)` | **0.820** | **36.15%** |

對 `pointId_next` (H=1.829)：

| 特徵 / 條件                                       | MI    | % of H(Y) |
|----------------------------------------------------|-------|-----------|
| 下一拍 spinId                                      | 0.117 |  6.42%    |
| 當前 pointId                                       | 0.089 |  4.85%    |
| 當前 actionId                                      | 0.065 |  3.58%    |
| 當前 spinId                                        | 0.045 |  2.48%    |
| 當前 handId                                        | 0.011 |  0.61%    |
| `(actionId, spinId)`                                | 0.085 |  4.64%    |
| `(actionId, spinId, handId_next)`                   | 0.109 |  5.93%    |
| `(actionId, spinId, handId_next, strikeId)`         | **0.122** |  **6.69%**    |

**結論**：
1. **actionId 預測**: 當前 actionId + spinId + strikeId 已可解釋 36% 不確定性。模型一定要有 `prev_actionId × prev_spinId × strikeId` 的 cross interaction。
2. **pointId 預測極困難**: 即使把所有 feature 全給, MI 也只到 6.7%, 表示 **pointId 主要靠 sequence-level 風格 + player tendency 才能預測**。單拍 feature 完全不夠。
3. **handId_next (對手手別) 對 pointId 的解釋僅 0.5%** — 雖然 PDF 強調這個, 但實際 MI 證明它本身不夠強, 必須跟 actionId 結合才有用。

---

## D. 玩家 (player) overlap (極嚴重的 cold-start 問題)

| 集合                          | 數量 |
|-------------------------------|------|
| Train 出現過的 gamePlayerId    | 166  |
| Test 出現過的 gamePlayerId     | 71   |
| Train ∩ Test                  | 40   |
| Test only (沒在 train 看過)   | **31**   |
| Train only                    | 126  |

對 test 1845 個 rally：

| 玩家見過狀態                    | rally 數 | 比例 |
|-------------------------------|---------|-------|
| 兩個 player 都在 train 看過      | 842     | **45.64%** |
| 一個 player 沒看過               | 888     | 48.13% |
| 兩個 player 都沒看過             | 115     |  6.23% |
| **至少一個沒看過 (總)**            | **1003**  | **54.36%** |

**Train 出現次數**: min=3, median=458, max=12260。**Test 出現次數**: min=35, median=91, max=660。
Train 中出現 <10 次的 rare player 數 = 2，test 玩家沒有屬於 train rare 的 (因為 test 玩家有 31 個完全沒見過, 而非「見過很少」)。

→ **player embedding 直接 lookup id 會在 54% rally 命中未知 player**。必須：
- (i) 用 player-agnostic feature 為主 (sex, handId, spinId, action tendency);
- (ii) 為 unseen player 設 special `<UNK>` embedding 並在訓練時 random-drop 已見 player → `<UNK>` 來模擬。

---

## E. Match overlap (完全不重疊 → 自然 split, 無洩漏)

| 集合          | 數量 |
|---------------|------|
| Train match   | 216  |
| Test match    |  79  |
| 交集          | **0**   |

`rally_uid` 範圍: train [1, 15187], test [15188, 21055] — 嚴格不重疊。

**結論**: 不會有「同一場比賽的不同 rally 跨 train/test」這種洩漏。但 cross validation 時應該 **按 match 切, 不可隨機 split**, 否則會高估表現 (因為同 match 內 player/打法極相似)。

---

## F. 長尾分布定量化 (macro-F1 是放大鏡)

**next-stroke** label 分布 (這是真正的 task1/task2 target)：

### actionId_next (19 類, 但實際只有 0..14 有樣本)

```
actionId   count   %      |  actionId   count   %
0              4   0.01% |  10        10480  19.15%
1          12713  23.23% |  11         3277   5.99%
2           4625   8.45% |  12         4044   7.39%
3           1664   3.04% |  13         4663   8.52%
4           2217   4.05% |  14          455   0.83%
5           3170   5.79% |  15            1   0.00%
6           5283   9.66% |  16            0
7           1131   2.07% |  17            0
8            316   0.58% |  18            0
9            674   1.23% |
```

- max / min(nonzero) ratio = **12713 / 1 = 12713** (極端不平衡)
- Gini = 0.6075, normalised entropy = 0.7700
- **15-18 在 next-stroke 中幾乎完全消失**

### pointId_next (10 類, 全部有樣本)

```
pointId  count   %
0          270   0.49%
1          580   1.06%
2         1920   3.51%
3          203   0.37%
4         2995   5.47%
5         6585  12.03%
6         4583   8.38%
7         9122  16.67%
8        12386  22.64%
9        16073  29.37%
```

- max / min ratio = 16073 / 203 = **79.2** (中度不平衡)
- Gini = 0.5226, normalised entropy = 0.7944

### macro-F1 上界 / 下界

- **下界 (全部猜 majority class)**: actionId macro-F1 = 0.0198, pointId macro-F1 = 0.0454
- **上界**: 1.0 (理想)
- **per-k majority baseline**: action 0.0435, point 0.0572
- **lookup-table baseline (~4 features)**: action 0.1874, point 0.1559
- **若只算 action 0..14 (排除 0-support 類別)**: 上界從 1.0 → 1.0, 但 baseline 會從 19 個 class 平均 1.0 拉高 (因為缺類別會被算成 0)。

**警示**: 19 個 class 中有 4 個 (15,16,17,18) 在 next-stroke 中樣本數 0 或 1。如果 evaluation 用 `labels=range(19)`，這些 class 的 F1=0, 拉低 macro 上界:
- 假設前 15 類都做到 F1=1, 後 4 類為 0 → macro-F1 = 15/19 = **0.789**
- 所以 **理論上界其實 ≈ 0.789**, 不是 1.0

而 pointId 全 10 類都有樣本 → 上界 ≈ 1.0。

---

## G. positionId / strikeId 的語義 (見 0.2, 0.3)

PDF 說 positionId「只在前兩拍有意義」, 完全驗證 — strikeNumber>=3 時 positionId 100% = 0。

但 sn=1, sn=2 內 positionId 分布也很有訊號:
- sn=1 (發球): {1: 7976, 0: 3353, 3: 2754, 2: 912} — 0 也很常見, 表示「未知/特殊發球站位」
- sn=2 (接發): {1: 5709, 2: 3839, 0: 3395, 3: 2052} — 1 與 2 較平均, 反映正反手位接發

→ **positionId 應該只在 strikeNumber<=2 的 row 餵給模型，sn>=3 直接 mask 掉**, 否則模型會學到「sn=3+ position 一定是 0」這種無用 pattern。

---

## H. 給後續模型的 inductive bias 結論 (含具體數字)

按優先級排序，每條都要在模型設計時硬編碼或強制：

### H.1 **必須先過濾「rally 結束標記」行才能算統計**
- train rally 末位 row pointId=0 比例 99.99%，actionId=0 比例 13.64%
- 否則所有 label 分布都被污染。Baseline LSTM 用 padding=0 又把這行當第 N+1 拍輸入 → 等於把「label=0 的 padding」當訓練樣本之一, 直接拉低 F1。

### H.2 **sequence length 偏移**: 模型必須能處理 sequence_len ∈ [1, 24]
- test 53.28% 序列長度 ≤ 2, 69.97% ≤ 3
- 訓練時應該以類似 test 的長度分布 sample (例如對 train rally 隨機 truncate 到 k ∈ {1..valid_N-1}, 加權使分布貼近 test)
- 否則 train 平均見 4.65 拍 → 學到的 long-term pattern 在 test 的 27.5% 1-拍 rally 上完全用不上

### H.3 **action prediction 需要做 strikeId-conditional masking**
- 預測下一拍 actionId, 必須先決定 strikeId_next:
  - 若 known k=1 → strikeId_next=2, 候選 actionId ∈ {1, 3, 4, 6, 7, 8, 9, 10, 11, 12} 共 10 類
  - 若 known k>=2 → strikeId_next=4, 候選 ∈ {1..14} 排除一些 → 14 類
- 不用 mask: model 會浪費 capacity 學「actionId 15-18 永遠不是 next」
- MI 證明 (strikeId, actionId) → action_next 的 MI = 0.614 nats (27% of H(Y))

### H.4 **54% test rally 有未見 player → 必須做 player-agnostic feature**
- 31/71 (43.6%) 的 test player 完全沒在 train 出現
- player embedding 直接 lookup 在 54.36% rally 上會吃 OOV
- 解法: (a) 用「玩家屬性聚合」(該 player 的 average action distribution, win rate, hand/spin 偏好) 取代 raw player_id; (b) train 時 random drop player_id (15-30%) → `<UNK>` 強制 fallback

### H.5 **server win rate 有強 player-level prior, 但 standalone 沒太多用**
- server win rate 整體 = 54.99%
- 各 player 的 server win rate std = 0.1322 (大個人差異, 31 號玩家 64%, 35 號 50%)
- 對 sgp 任務 (AUC), 「server win rate × receiver win rate × match game stage」是強 baseline
- 但別期待 >0.6 AUC, 因為 player win rate 對未見 player 沒用 (54% test 受影響)

### H.6 **pointId 預測非常困難, 必須靠 sequence-level memory**
- 所有單拍 feature 對 pointId_next 的 MI 都 < 7%
- 連 (action, spin, hand_next, strike) 4 個 feature joint MI 也只 6.69%
- 表示 pointId 主要由「整個 rally 的戰術節奏 / player 偏好」決定
- 推論: pointId head 應該用 LSTM/Transformer 的最終 hidden state, 不能只看當前拍

### H.7 **serverGetPoint 對 train 99.88% 可由 last_is_server 推, 但對 test 此規則無效**
- train: `sgp == (last_valid_player == server)` 準確率 99.88%
- test: 因為 known sequence 不是 rally 結束的, 此規則完全失效 (test last is server 比例 56.75% 但 sgp 真實 ~55%)
- → 不要用「last_is_server」當 test feature, 否則 train-test mismatch 嚴重
- 真正可用: 「整個 known sequence 中 server 出現次數 / receiver 出現次數比」、score 差、player win rate

### H.8 **macro-F1 真實上界 actionId ≈ 0.79, pointId ≈ 1.0**
- 若評分用 `labels=range(19)`, 因 actionId 15-18 在 next-stroke 樣本中 support=0 或 1, F1 必為 0
- 上界估計: 15/19 ≈ 0.789
- → 模型不需追求 action F1 > 0.79, 把 0.4 (action) × 0.79 + 0.4 (point) × 0.8 + 0.2 (sgp) × 0.7 = 0.776 已是極接近天花板
- 實際 baseline 起步 0.4 ~ 0.5 就算合格

### H.9 **match 完全不重疊, CV 必須用 match-level k-fold**
- train ∩ test match = 0, 嚴格分離
- 訓練時若隨機 split rally 會大幅高估 (同 match 內 rally 太像), 必須按 match split

### H.10 **positionId 在 sn>=3 完全 = 0, 模型應該對 sn>=3 mask 掉這個 feature**
- 否則 embedding 會把 0 學成「rally 中段」, 而 sn=1/2 也有 0 (未知站位), 兩者混淆

### H.11 **actionId=0 是「未知」標記, 不是真正的球種**
- 在 valid 中 actionId=0 出現 3551 次 (5.09%), 大多在 strikeId=1 (3547 個發球)
- 在 next-stroke label 中 actionId=0 只有 4 個樣本 → 預測時可以直接 mask 掉

### H.12 **訓練樣本擴充**: 每個 train rally 可以產生 (N-1) 個 next-stroke 樣本
- 14995 rallies, valid 有效拍 mean=4.65 → 可生成 54717 個 next-stroke 訓練樣本 (見 06_baseline.json)
- 比「每 rally 只用最終一個 sgp」豐富 3.6 倍
- 但要小心 same-rally leakage (CV split 必須按 rally_uid, 不是按樣本)

---

## I. 訓練資料推薦 pipeline

```
1. Load train.csv
2. 過濾掉 rally 結束標記行: df = df[df.strikeNumber != df.groupby(rally).strikeNumber.max()]
3. 對每 rally R 生成 (N_R - 1) 個 next-stroke 訓練樣本:
   sample(k) = {
       input  = R[:k],          # 前 k 拍
       label_action = R[k].actionId,
       label_point  = R[k].pointId,
       label_sgp    = R 整 rally 的 sgp
   }
4. 加權: 為了配合 test 短序列分布, 對 k=1,2,3 的樣本上采樣 (test 中佔 70%, train 中只有 50%)
5. CV: 按 match split 5-fold
6. Features:
   - per-stroke: strikeId, handId, strengthId, spinId, pointId, actionId, scoreSelf, scoreOther
   - per-stroke onehot: positionId (但只在 sn<=2 時 active)
   - per-rally: sex, server_winrate (lookup, OOV→0.5), receiver_winrate, numberGame, match_stage
   - sequence-level (LSTM hidden): 全 sequence hidden state -> 3 個 head
7. Heads:
   - action head: softmax over {0..14} (mask 15-18)
   - 對 k=1 input 額外限制候選 ∈ {1,3,4,6,7,8,9,10,11,12} (接發拍)
   - point head: softmax over {0..9}
   - sgp head: sigmoid, BCE loss
8. Loss weighting: 0.4 action + 0.4 point + 0.2 sgp, action 用 focal loss + class-balanced re-weighting (因為 12713:1 不平衡)
9. 預測時 test: 直接餵 known sequence, 取最後 hidden 預測 next-stroke; sgp 取最後 hidden 過 sigmoid
```

## J. 中介結果檔案

- `/literature/eda/01_basic.out` ~ `/literature/eda/12_last_vs_other.out`: 各分析的 raw output
- `/literature/eda/02_seq_length.json`: 序列長度統計
- `/literature/eda/06_baseline.json`: per-k baseline F1
- `/literature/eda/next_stroke_samples.csv`: 54717 個建構好的 next-stroke 訓練樣本 (含 input 特徵 + label), 可直接被後續實驗腳本使用
