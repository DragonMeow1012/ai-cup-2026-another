"""快速 GBDT 超參掃描:對 action/point 各建 OOF,套後處理報 honest F1。
寫 /tmp/tune_out.txt(逐行,單行乾淨)。
用法: python scripts/tune_build.py
"""
import sys, os
sys.path.insert(0, "/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP")
os.chdir("/mnt/wdc4tb/users/jamessu/_yokai_home/2026_AICUP")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import lightgbm as lgb
from sklearn.metrics import f1_score
from src import honesteval as H, features as F, gbdt as G

AN, PN = 19, 10
IMP = [15, 16, 17, 18]


def macro(y, p):
    return f1_score(y, p, average="macro")


def fit(X, y, params):
    classes = np.unique(y)
    p = dict(objective="multiclass", num_class=len(classes), n_jobs=4,
             verbose=-1, force_col_wise=True, random_state=42, subsample=0.8,
             subsample_freq=1, colsample_bytree=0.8, **params)
    m = lgb.LGBMClassifier(**p)
    m.fit(X, y)
    return m


def build_oof(params):
    tr_raw, te_raw = H.load_data()
    pmf, probs = H.test_prefix_pmf(te_raw)
    fc = G.feature_cols_from(F.rally_to_arrays(tr_raw[tr_raw.rally_uid == tr_raw.rally_uid.iloc[0]]))
    folds = H.match_folds(tr_raw, n_splits=5, seed=42)
    PA, PP, YA, YP, FOLD = [], [], [], [], []
    for fi, (trm, hom) in enumerate(folds):
        tdf = tr_raw[tr_raw.match.isin(trm)]
        ho = tr_raw[tr_raw.match.isin(hom)]
        es = H.build_eval_set(ho, pmf, probs, seed=42 + fi, include_terminal_target=True)
        ta = [F.rally_to_arrays(g) for _, g in tdf.groupby("rally_uid")]; ta = [a for a in ta if a["n_real"] >= 1]
        Xtr, yA, yP = F.build_train_xy(ta, True, fc)
        Xev = F.build_eval_x(es["prefixes"], fc)
        mA = fit(Xtr, yA, params); mP = fit(Xtr, yP, params)
        PA.append(G.proba_full(mA, Xev, AN)); PP.append(G.proba_full(mP, Xev, PN))
        YA.append(es["y_action"]); YP.append(es["y_point"]); FOLD.append(np.full(len(Xev), fi))
    return (np.concatenate(PA), np.concatenate(PP), np.concatenate(YA),
            np.concatenate(YP), np.concatenate(FOLD))


def honest(pa, pp, yA, yP, fold):
    pa = pa.copy(); pa[:, IMP] = 0
    pri_a = np.bincount(yA, minlength=AN).astype(float) + 1; pri_a /= pri_a.sum()
    pri_p = np.bincount(yP, minlength=PN).astype(float) + 1; pri_p /= pri_p.sum()
    tr = np.where(fold < 4)[0]
    ba = max(np.linspace(0, 1.2, 13), key=lambda b: macro(yA[tr], (pa[tr] / pri_a ** b).argmax(1)))
    bp = max(np.linspace(0, 1.2, 13), key=lambda b: macro(yP[tr], (pp[tr] / pri_p ** b).argmax(1)))
    fa = np.mean([macro(yA[fold == f], (pa[fold == f] / pri_a ** ba).argmax(1)) for f in range(5)])
    fp = np.mean([macro(yP[fold == f], (pp[fold == f] / pri_p ** bp).argmax(1)) for f in range(5)])
    return fa, fp, ba, bp


CONFIGS = {
    "base":  dict(learning_rate=0.05, num_leaves=31, min_child_samples=40, reg_lambda=1.0, n_estimators=300),
    "deep":  dict(learning_rate=0.03, num_leaves=63, min_child_samples=20, reg_lambda=1.0, n_estimators=600),
    "shal":  dict(learning_rate=0.03, num_leaves=15, min_child_samples=60, reg_lambda=2.0, n_estimators=800),
    "reg":   dict(learning_rate=0.04, num_leaves=31, min_child_samples=30, reg_lambda=3.0, n_estimators=500),
}

lines = []
for name, params in CONFIGS.items():
    pa, pp, yA, yP, fold = build_oof(params)
    fa, fp, ba, bp = honest(pa, pp, yA, yP, fold)
    lines.append(f"{name}: F1a={fa:.4f} F1p={fp:.4f} honest={0.4*fa+0.4*fp+0.2*0.604:.4f} "
                 f"LBproj={0.4*fa+0.4*fp+0.2*0.96:.4f} (ba={ba:.2f} bp={bp:.2f})")
    with open("/tmp/tune_out.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
