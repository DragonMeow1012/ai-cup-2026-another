"""logit-adjustment 後處理實驗 (Menon 2021) — 攻 action 長尾。
在現有 OOF 機率上套 logit += tau*log(prior), 與 sqrt-prior 比較(兩者都是 prior 校正,
但形式不同)。nested: fold0-3 選 tau, 5-fold 報。寫 /tmp/la_out.txt(單行)。
用法: python scripts/logit_adjust.py gbdt_base xgb_base cat_base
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


def main():
    tags = sys.argv[1:] or ["gbdt_base", "xgb_base", "cat_base"]
    cs = [np.load(f"{CACHE}/{t}.npz") for t in tags]
    base = cs[0]; yA, yP, fold = base["yA"], base["yP"], base["fold"]
    pa = sum(c["pa_proba"].astype(float) for c in cs) / len(cs); pa[:, IMP] = 0
    pp = sum(c["pp_proba"].astype(float) for c in cs) / len(cs)
    pri_a = np.bincount(yA, minlength=AN).astype(float) + 1; pri_a /= pri_a.sum()
    pri_p = np.bincount(yP, minlength=PN).astype(float) + 1; pri_p /= pri_p.sum()
    tr = np.where(fold < 4)[0]
    logpa = np.log(pa + 1e-12); logpp = np.log(pp + 1e-12)

    def search(logp, y, pri, NC):
        best = (-1, 0)
        for tau in np.linspace(0, 2.0, 21):
            adj = logp - tau * np.log(pri + 1e-12)   # 減去 prior = 提升稀有類
            sc = macro(y[tr], adj[tr].argmax(1))
            if sc > best[0]:
                best = (sc, tau)
        tau = best[1]
        adj = logp - tau * np.log(pri + 1e-12)
        f5 = [macro(y[fold == f], adj[fold == f].argmax(1)) for f in range(5)]
        return tau, np.mean(f5), np.std(f5)

    ta, fa, sa = search(logpa, yA, pri_a, AN)
    tp, fp, sp = search(logpp, yP, pri_p, PN)
    line = (f"tags={tags} | LA action: tau={ta:.2f} F1a={fa:.4f}+/-{sa:.4f} | "
            f"LA point: tau={tp:.2f} F1p={fp:.4f}+/-{sp:.4f} | "
            f"honest={0.4*fa+0.4*fp+0.2*0.607:.4f} LBproj={0.4*fa+0.4*fp+0.2*0.96:.4f} "
            f"(vs sqrt-prior best 0.320/0.391)")
    with open("/tmp/la_out.txt", "w") as f:
        f.write(line + "\n")


if __name__ == "__main__":
    main()
