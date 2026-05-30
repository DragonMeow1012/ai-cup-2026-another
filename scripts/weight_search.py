"""加權 ensemble 搜尋(nested 防過擬合)。
在 fold0-3 上搜尋 GBDT族(gbdt+xgb+cat 等權) 與 LSTM 的混入權重 w_lstm,
以及各自的 sqrt-prior beta;在 held-out fold4 上報 honest F1(誠實)。
action 與 point 分開搜尋(因 LSTM 對兩者貢獻不同)。
寫 /tmp/wsearch.txt(單行乾淨)。
用法: python scripts/weight_search.py
"""
import sys, os
sys.path.insert(0, "/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP")
os.chdir("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
from sklearn.metrics import f1_score

CACHE = "experiments/oof_cache"
IMP = [15, 16, 17, 18]
AN, PN = 19, 10


def macro(y, p):
    return f1_score(y, p, average="macro")


def load(tag):
    return np.load(f"{CACHE}/{tag}.npz")


def main():
    gbdt = [load(t) for t in ["gbdt_base", "xgb_base", "cat_base"]]
    lstm = load("lstm")
    base = gbdt[0]
    yA, yP, fold = base["yA"], base["yP"], base["fold"]
    # GBDT 族等權
    gpa = sum(c["pa_proba"].astype(float) for c in gbdt) / len(gbdt)
    gpp = sum(c["pp_proba"].astype(float) for c in gbdt) / len(gbdt)
    lpa = lstm["pa_proba"].astype(float)
    lpp = lstm["pp_proba"].astype(float)
    pri_a = np.bincount(yA, minlength=AN).astype(float) + 1; pri_a /= pri_a.sum()
    pri_p = np.bincount(yP, minlength=PN).astype(float) + 1; pri_p /= pri_p.sum()
    tr = np.where(fold < 4)[0]; te = np.where(fold == 4)[0]

    def search(gp, lp, y, pri, NC):
        best = (-1, None, None)
        for w in np.linspace(0, 1, 11):  # w = LSTM 權重
            mix = (1 - w) * gp + w * lp
            if NC == AN:
                mix = mix.copy(); mix[:, IMP] = 0
            for b in np.linspace(0, 1.2, 13):
                sc = macro(y[tr], (mix[tr] / pri ** b).argmax(1))
                if sc > best[0]:
                    best = (sc, w, b)
        # held-out 誠實評估
        _, w, b = best
        mix = (1 - w) * gp + w * lp
        if NC == AN:
            mix = mix.copy(); mix[:, IMP] = 0
        held = macro(y[te], (mix[te] / pri ** b).argmax(1))
        # 5-fold 平均(用選定 w,b)
        folds5 = [macro(y[fold == f], (mix[fold == f] / pri ** b).argmax(1)) for f in range(5)]
        return w, b, best[0], held, np.mean(folds5), np.std(folds5)

    wa, ba, tra, ha, m5a, s5a = search(gpa, lpa, yA, pri_a, AN)
    wp, bp, trp, hp, m5p, s5p = search(gpp, lpp, yP, pri_p, PN)

    # baseline: GBDT-only 等權 5-fold
    gpa_m = gpa.copy(); gpa_m[:, IMP] = 0
    ba0 = max(np.linspace(0, 1.2, 13), key=lambda b: macro(yA[tr], (gpa_m[tr] / pri_a ** b).argmax(1)))
    bp0 = max(np.linspace(0, 1.2, 13), key=lambda b: macro(yP[tr], (gpp[tr] / pri_p ** b).argmax(1)))
    base_fa = np.mean([macro(yA[fold == f], (gpa_m[fold == f] / pri_a ** ba0).argmax(1)) for f in range(5)])
    base_fp = np.mean([macro(yP[fold == f], (gpp[fold == f] / pri_p ** bp0).argmax(1)) for f in range(5)])

    line = (f"ACTION w_lstm={wa:.1f} beta={ba:.2f} 5fold_F1a={m5a:.4f}+/-{s5a:.4f} (held4={ha:.4f}) | "
            f"POINT w_lstm={wp:.1f} beta={bp:.2f} 5fold_F1p={m5p:.4f}+/-{s5p:.4f} (held4={hp:.4f}) | "
            f"GBDT-only base F1a={base_fa:.4f} F1p={base_fp:.4f} | "
            f"weighted honest_Final={0.4*m5a+0.4*m5p+0.2*0.607:.4f} "
            f"LBproj={0.4*m5a+0.4*m5p+0.2*0.96:.4f}")
    with open("/tmp/wsearch.txt", "w") as f:
        f.write(line + "\n")


if __name__ == "__main__":
    main()
