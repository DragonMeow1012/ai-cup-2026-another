import os
os.environ.setdefault("OMP_NUM_THREADS","2")
import numpy as np, collections
from src import honesteval as H
tr,te=H.load_data()
ks,probs=H.test_prefix_pmf(te)

# test 真實 prefix 長度分布
tlens=te.groupby('rally_uid').strikeNumber.max()
tc=collections.Counter(tlens.tolist()); tn=len(tlens)

# honest-eval 5-fold 合併的 k_used 分布
tr_real=H.strip_end_marker(tr)
allk=[]
folds=H.match_folds(tr,5,42)
for fi,(trm,hom) in enumerate(folds):
    ho=tr[tr.match.isin(hom)]
    es=H.build_eval_set(ho,ks,probs,seed=42+fi,include_terminal_target=True)
    allk.extend(es['k_used'].tolist())
ec=collections.Counter(allk); en=len(allk)

print('len | test%  | eval%  ')
for k in range(1,9):
    print(f' {k}  | {100*tc.get(k,0)/tn:5.1f} | {100*ec.get(k,0)/en:5.1f}')
print(f'test median={tlens.median()}  eval median={np.median(allk)}')
print(f'test mean={tlens.mean():.2f}  eval mean={np.mean(allk):.2f}')
