# for each affected public detector: changes left after the repair, by time segment, and whether label replay sees them
import json
from common import *
R=[r for r in json.load(open('results/public_ocsvm_lin_ocsvm_rbf_sgd_iforest_skl2onnx1.20.0.json')) if r['changed']]
S=public_sets(); out=[]
for q in R:
    r,h=S[q['ds']]; X=MinMaxScaler().fit(r[:h]).transform(r); c=check_end(q['ds'],len(X),h); e=make(q['est'],q['nu']).fit(X[:h]); m=repair(export(e,X.shape[1]),-1)
    df=e.decision_function(X).ravel(); near=np.argsort(np.abs(df),kind='stable')[:4000]; keep=np.unique(np.r_[near,np.flatnonzero(df==0)])
    l,_=infer(m,X[keep]); ch=np.zeros(len(X),bool); ch[keep]=l!=e.predict(X[keep]); assert ch.sum()==q['repaired'],(q,ch.sum())
    d=dict(est=q['est'],ds=q['ds'],nu=q['nu'],before_test=q['test'],replay_found=q['flag']['pool'],rep_train=int(ch[:h].sum()),rep_check=int(ch[h:c].sum()),rep_test=int(ch[c:].sum())); out.append(d)
    if q['test'] or d['rep_test']: print(d,flush=True)
json.dump(out,open('results/repair_split.json','w'),indent=1)
