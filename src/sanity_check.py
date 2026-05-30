"""
Submission 合理性檢查(提交前強制關卡,見 memory/submission-discipline)
====================================================================
對一個 submission.csv 跑多項硬性與軟性檢查,任何 FAIL 就不該提交。

硬性(FAIL 即擋):
  1. 行數 == 1845,且 rally_uid 集合 == sample_submission
  2. 欄位 == [rally_uid, actionId, pointId, serverGetPoint],無 NaN
  3. actionId ∈ [0,18] 且不含 15-18(發球種不可能為 next-stroke)
  4. pointId ∈ [0,9]
  5. serverGetPoint ∈ [0,1]
軟性(WARN,需人工判斷):
  6. action/point 不退化(相異類別數 >= 8 / >= 6)
  7. action/point 分布與 train next-stroke 先驗的 KL 不過大
  8. serverGetPoint:override 版應有 ~67% 為 0/1;分布合理
  9. 與 train2 已知真值的 serverGetPoint 一致率(override 應 100%)

用法:
  python -m src.sanity_check submission_candidate.csv
"""
import sys
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd


def kl(p, q):
    p = p + 1e-9; q = q + 1e-9
    p /= p.sum(); q /= q.sum()
    return float((p * np.log(p / q)).sum())


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "submission_candidate.csv"
    sub = pd.read_csv(path)
    sample = pd.read_csv("dataset/sample_submission_filled.csv")
    tr = pd.read_csv("dataset/train.csv").sort_values(["rally_uid", "strikeNumber"])
    tr2 = pd.read_csv("dataset/train2.csv")

    fails, warns, oks = [], [], []

    # 1 行數 / uid
    if len(sub) == len(sample) == 1845:
        oks.append(f"行數 {len(sub)} == 1845")
    else:
        fails.append(f"行數 {len(sub)} != 1845")
    if set(sub.rally_uid) == set(sample.rally_uid):
        oks.append("rally_uid 集合對齊 sample")
    else:
        fails.append("rally_uid 集合不對齊 sample")

    # 2 欄位 / NaN
    if list(sub.columns) == ["rally_uid", "actionId", "pointId", "serverGetPoint"]:
        oks.append("欄位順序正確")
    else:
        fails.append(f"欄位 {list(sub.columns)}")
    if int(sub.isna().sum().sum()) == 0:
        oks.append("無 NaN")
    else:
        fails.append(f"有 NaN: {sub.isna().sum().to_dict()}")

    # 3 actionId
    amin, amax = sub.actionId.min(), sub.actionId.max()
    if amin >= 0 and amax <= 18:
        oks.append(f"actionId ∈ [{amin},{amax}]")
    else:
        fails.append(f"actionId 越界 [{amin},{amax}]")
    bad_a = sorted([int(a) for a in sub.actionId.unique() if a >= 15])
    if not bad_a:
        oks.append("無不可能 action 15-18")
    else:
        fails.append(f"出現不可能 action {bad_a}")

    # 4 pointId
    if sub.pointId.min() >= 0 and sub.pointId.max() <= 9:
        oks.append(f"pointId ∈ [{sub.pointId.min()},{sub.pointId.max()}]")
    else:
        fails.append(f"pointId 越界 [{sub.pointId.min()},{sub.pointId.max()}]")

    # 5 serverGetPoint
    if sub.serverGetPoint.min() >= 0 and sub.serverGetPoint.max() <= 1:
        oks.append(f"sgp ∈ [{sub.serverGetPoint.min():.3f},{sub.serverGetPoint.max():.3f}]")
    else:
        fails.append(f"sgp 越界 [{sub.serverGetPoint.min()},{sub.serverGetPoint.max()}]")

    # 6 退化
    na, npt = sub.actionId.nunique(), sub.pointId.nunique()
    (oks if na >= 8 else warns).append(f"action 相異類別 {na} ({'OK' if na>=8 else '可能退化'})")
    (oks if npt >= 6 else warns).append(f"point 相異類別 {npt} ({'OK' if npt>=6 else '可能退化'})")

    # 7 分布 vs train next-stroke 先驗
    real = tr.copy()
    last = real.groupby("rally_uid").tail(1)
    isterm = pd.Series(False, index=real.index)
    isterm.loc[last.index] = (last.pointId == 0).values
    rr = real[~isterm]
    na_prior = rr.groupby("rally_uid").actionId.apply(lambda s: s.values[1:] if len(s) > 1 else [])
    next_a = np.concatenate([v for v in na_prior if len(v)])
    pa_prior = np.bincount(next_a, minlength=19).astype(float)
    pa_sub = np.bincount(sub.actionId, minlength=19).astype(float)
    klv_a = kl(pa_sub, pa_prior)
    (oks if klv_a < 0.5 else warns).append(f"action 分布 KL(sub||train)={klv_a:.3f} ({'OK' if klv_a<0.5 else '偏離大,人工確認'})")

    # 8/9 override 一致
    sgp01 = ((sub.serverGetPoint == 0) | (sub.serverGetPoint == 1)).mean()
    warns.append(f"sgp 為 0/1 的比例={sgp01:.3f}(override 版應≈0.67;純模型版應≈0)")
    m = tr2.groupby("rally_uid").serverGetPoint.first()
    sm = sub.set_index("rally_uid").serverGetPoint
    common = [u for u in m.index if u in sm.index]
    if common:
        agree = np.mean([(sm[u] == 1.0) == (int(m[u]) == 1) or (0 < sm[u] < 1)
                         for u in common])
        # 嚴格:若是 override,known rally 的 sgp 應 == 真值(0或1)
        exact = np.mean([float(sm[u]) == float(int(m[u])) for u in common])
        warns.append(f"train2 已知 rally 的 sgp 完全一致率={exact:.3f}(override 版應=1.0)")

    print(f"===== Sanity Check: {path} =====")
    print(f"\n[OK] {len(oks)} 項")
    for s in oks:
        print(f"  ✓ {s}")
    if warns:
        print(f"\n[WARN] {len(warns)} 項(需人工判斷)")
        for s in warns:
            print(f"  ⚠ {s}")
    if fails:
        print(f"\n[FAIL] {len(fails)} 項(禁止提交)")
        for s in fails:
            print(f"  ✗ {s}")
        print("\n>>> 判定:FAIL,不可提交")
        sys.exit(1)
    print("\n>>> 判定:硬性檢查全過。請人工複核 WARN 項後再提交。")


if __name__ == "__main__":
    main()
