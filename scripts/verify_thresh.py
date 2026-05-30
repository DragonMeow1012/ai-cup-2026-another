"""嚴格驗證 threshold-bias 是否真增益,還是 nested-eval 洩漏。
關鍵:tune_bias 只能看 fold0-3,評分只能在【真正 held-out fold4】。
再做 5 種 (train_folds, test_fold) leave-one-fold 旋轉,報 held-out only 平均,
對照 base sqrt-prior 的 held-out only。寫 /tmp/vt_out.txt。
用法: python scripts/verify_thresh.py gbdt_base xgb_base cat_base
"""
import sys, os
sys.path.insert(0, "/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP")
os.chdir("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
from sklearn.metrics import f1_score
from src import postproc_select as PS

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

    def run_target(proba, y, NC, mask):
        base_held, sp_held, bias_held = [], [], []
        for test_f in range(5):
            tr = np.where(fold != test_f)[0]
            te = np.where(fold == test_f)[0]
            pri = np.bincount(y[tr], minlength=NC).astype(float) + 1; pri /= pri.sum()
            # base: raw argmax (mask only)
            base_held.append(macro(y[te], proba[te].argmax(1)))
            # sqrt-prior: beta tuned on tr, eval te
            b = max(np.linspace(0, 1.2, 13), key=lambda bb: macro(y[tr], (proba[tr] / pri ** bb).argmax(1)))
            adj = proba / pri ** b
            sp_held.append(macro(y[te], adj[te].argmax(1)))
            # sqrt-prior + per-class bias: bias tuned on tr ONLY, eval te ONLY
            bias = PS.tune_bias(adj[tr], y[tr], NC, mask=mask)
            bias_held.append(macro(y[te], (np.log(adj[te] + 1e-12) + bias).argmax(1)))
        return (np.mean(base_held), np.std(base_held),
                np.mean(sp_held), np.std(sp_held),
                np.mean(bias_held), np.std(bias_held))

    ba = run_target(pa, yA, AN, IMP)
    bp = run_target(pp, yP, PN, None)
    lines = []
    lines.append("=== ACTION (held-out-only, 5-fold rotation) ===")
    lines.append(f"  raw    F1a={ba[0]:.4f}+/-{ba[1]:.4f}")
    lines.append(f"  sqrt   F1a={ba[2]:.4f}+/-{ba[3]:.4f}")
    lines.append(f"  +bias  F1a={ba[4]:.4f}+/-{ba[5]:.4f}  (delta vs sqrt={ba[4]-ba[2]:+.4f})")
    lines.append("=== POINT (held-out-only) ===")
    lines.append(f"  raw    F1p={bp[0]:.4f}+/-{bp[1]:.4f}")
    lines.append(f"  sqrt   F1p={bp[2]:.4f}+/-{bp[3]:.4f}")
    lines.append(f"  +bias  F1p={bp[4]:.4f}+/-{bp[5]:.4f}  (delta vs sqrt={bp[4]-bp[2]:+.4f})")
    honest_sqrt = 0.4*ba[2]+0.4*bp[2]+0.2*0.607
    honest_bias = 0.4*ba[4]+0.4*bp[4]+0.2*0.607
    lines.append(f"=== honest Final: sqrt={honest_sqrt:.4f}  +bias={honest_bias:.4f}  delta={honest_bias-honest_sqrt:+.4f} ===")
    lines.append(f"=== LBproj(override): sqrt={0.4*ba[2]+0.4*bp[2]+0.2*0.96:.4f}  +bias={0.4*ba[4]+0.4*bp[4]+0.2*0.96:.4f} ===")
    with open("/tmp/vt_out.txt", "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
