from src import leak_override as L, anchor_eval as A

t = A.leaked_truth()
print("AUC_u  AUC_full  dFinal_vs_baseline(0.637)")
for au in [0.50, 0.55, 0.60, 0.637, 0.70, 1.0]:
    e = L.estimate_full_auc_after_override(t, auc_unknown=au)
    print("%.3f  %.4f   %+.4f" % (au, e["auc_full"], 0.2 * (e["auc_full"] - 0.637)))
e = L.estimate_full_auc_after_override(t, auc_unknown=0.637)
print("counts pos_k=%d neg_k=%d pos_u=%d neg_u=%d" %
      (e["pos_k"], e["neg_k"], e["pos_u"], e["neg_u"]))
