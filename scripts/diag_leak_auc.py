import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score, f1_score

sub = pd.read_csv("submission.csv")
tr2 = pd.read_csv("dataset/train2.csv")

# True serverGetPoint for leaked rallies
leak = tr2.groupby("rally_uid").serverGetPoint.first()
subi = sub.set_index("rally_uid")

# 1) Real AUC of shipped submission ON the 1236 leaked rallies (a true partial-LB signal)
y_true = leak.values
s_pred = subi.loc[leak.index, "serverGetPoint"].values
auc_shipped = roc_auc_score(y_true, s_pred)
print(f"[REAL SIGNAL] Shipped submission AUC on 1236 leaked rallies: {auc_shipped:.4f}")

# 2) If they had HARD-applied the leak (set known to exact 0/1), AUC over ALL 1845:
#    estimate: knowns exact, unknowns = current model prob
s_oracle = subi["serverGetPoint"].copy().astype(float)
s_oracle.loc[leak.index] = leak.values.astype(float)
# we only have truth for leaked rallies, so measure AUC on the 1236 (should be 1.0)
print(f"[CHECK] AUC on leaked after hard-apply: {roc_auc_score(y_true, s_oracle.loc[leak.index].values):.4f} (sanity=1.0)")

# 3) What fraction of test AUC pairs are 'resolvable' by leak alone?
n = 1845; k = 1236
print(f"\nLeaked coverage: {k}/{n} = {k/n:.1%} of test rallies have known serverGetPoint")
print(f"Leaked base rate (pos): {y_true.mean():.4f}")

# 4) Estimate full-test AUC if knowns=exact, unknowns=random(0.5)
#    using leaked base rate as proxy for unknown base rate
pos_k = int(y_true.sum()); neg_k = k - pos_k
n_unk = n - k
pos_u = int(round(n_unk * y_true.mean())); neg_u = n_unk - pos_u
P = pos_k + pos_u; N = neg_k + neg_u
correct = pos_k*neg_k + pos_k*neg_u + pos_u*neg_k + 0.5*(pos_u*neg_u)
auc_est = correct/(P*N)
print(f"Estimated full-test AUC with hard-leak + random unknowns: {auc_est:.4f}")
print(f"  -> Final AUC contribution: 0.2*{auc_est:.3f} = {0.2*auc_est:.4f}")
print(f"  vs baseline AUC~0.578 -> 0.2*0.578 = {0.2*0.578:.4f}  (delta on Final = {0.2*(auc_est-0.578):+.4f})")
