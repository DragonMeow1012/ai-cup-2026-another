import os
os.environ.setdefault("OMP_NUM_THREADS","2")
import numpy as np
from sklearn.metrics import f1_score
# 用 honest-eval 的 OOF, 但需要 k_used. gbdt_base 沒存 k_used. 重建一次帶 k 的 eval.
from src import honesteval as H, features as F, gbdt as G
import pandas as pd
tr,te=H.load_data()
ks,probs=H.test_prefix_pmf(te)
print('=== test 真實 prefix 長度分布 ===')
lens=te.groupby('rally_uid').strikeNumber.max()
import collections
c=collections.Counter(lens.tolist())
for k in sorted(c)[:10]:
    print(f'  prefix_len={k}: {c[k]} ({100*c[k]/len(lens):.1f}%)')
print(f'  median={lens.median()} mean={lens.mean():.2f}')

# F1 by prefix length: 在一個 fold 上訓練, holdout 用不同固定 k 評
folds=H.match_folds(tr,5,42)
tr_m,ho_m=folds[0]
train_df=tr[tr.match.isin(tr_m)]
fc=G.feature_cols_from(F.rally_to_arrays(tr[tr.rally_uid==tr.rally_uid.iloc[0]]))
tr_arr=[F.rally_to_arrays(g) for _,g in train_df.groupby('rally_uid')]; tr_arr=[a for a in tr_arr if a['n_real']>=1]
Xtr,yA,yP=F.build_train_xy(tr_arr,True,fc)
mA=G.train_multiclass(Xtr,yA,n_estimators=300)
mP=G.train_multiclass(Xtr,yP,n_estimators=300)
# holdout: 對每個 rally 用固定 k 評
ho_full=tr[tr.match.isin(ho_m)]
ho_real=H.strip_end_marker(ho_full)
pri_a=np.bincount(yA,minlength=19).astype(float)+1; pri_a/=pri_a.sum()
pri_p=np.bincount(yP,minlength=10).astype(float)+1; pri_p/=pri_p.sum()
print()
print('=== F1 by prefix 長度 k (固定 k 評, beta=0.5) ===')
for kfix in [1,2,3,4,5]:
    prefixes,ya,yp=[],[],[]
    for uid,g in ho_full.groupby('rally_uid'):
        g=g.sort_values('strikeNumber')
        pid=g.pointId.to_numpy(); has_t=pid[-1]==0; R=len(g)-1 if has_t else len(g)
        if R<kfix+1 and not (has_t and R==kfix): 
            if kfix>R: continue
        if kfix>R: continue
        gr=g.iloc[:-1] if has_t else g
        prefixes.append(gr.iloc[:kfix])
        tgt=g.iloc[kfix]
        ya.append(int(tgt.actionId)); yp.append(int(tgt.pointId))
    if len(ya)<30: 
        print(f'  k={kfix}: n={len(ya)} too few'); continue
    Xe=F.build_eval_x(prefixes,fc)
    pa=G.proba_full(mA,Xe,19); pa[:,[15,16,17,18]]=0
    pp=G.proba_full(mP,Xe,10)
    fa=f1_score(ya,(pa/pri_a**0.5).argmax(1),average='macro')
    fp=f1_score(yp,(pp/pri_p**0.5).argmax(1),average='macro')
    print(f'  k={kfix}: n={len(ya)} F1a={fa:.4f} F1p={fp:.4f}')
