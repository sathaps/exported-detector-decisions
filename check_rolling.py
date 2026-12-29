# pandas rolling std (running update) against the std computed directly on each window
import json
from common import *
from numpy.lib.stride_tricks import sliding_window_view as sw
import pandas, numpy; print('pandas',pandas.__version__,'numpy',numpy.__version__)
def exact(v): v=np.asarray(v,float).reshape(len(v),-1); return np.stack([sw(v[:,j],W).std(axis=1,ddof=1) for j in range(v.shape[1])],1)
def roll_pandas(v): return pd.DataFrame(np.asarray(v,float)).rolling(W).std().dropna().values  # running update
o={}
free,runs=skab()
for k in list(NAB)+['ai4i']:
    v=nab(k) if k in NAB else ai4i('Air temperature'); a=roll_pandas(v); b=exact(v); h=len(a)//2; flat=(sw(v,W).max(1)==sw(v,W).min(1))
    u,c=np.unique(a[:h],return_counts=True); u2,c2=np.unique(b[:h],return_counts=True)
    o[k]=dict(n=len(a),train=h,flat=int(flat.sum()),flat_train=int(flat[:h].sum()),zero_pandas=int((a==0).sum()),zero_pandas_train=int((a[:h]==0).sum()),zero_exact=int((b==0).sum()),zero_exact_train=int((b[:h]==0).sum()),maxdiff=float(np.abs(a-b).max()),largest_group_pandas=int(c.max()),largest_group_exact=int(c2.max()),pandas_on_flat_max=float(a.ravel()[flat].max()) if flat.any() else None)
    print(k,o[k])
for k in ('keyupdown','keyhold','ai4i','ambient'):
    v=nab(k) if k in NAB else ai4i('Air temperature'); r=exact(v); h=len(r)//2; X=MinMaxScaler().fit(r[:h]).transform(r); c=check_end(k,len(X),h)
    for nu in (.01,.05,.1):
        for e_ in ('ocsvm_lin','ocsvm_rbf','iforest'):
            e=make(e_,nu).fit(X[:h]); q,_=evaluate(e,export(e,1),e_,X,h,c); print(k,nu,e_,{t:q[t] for t in ('changed','src_tie_changed','exp_tie_changed','flips','test','repaired') if t in q},flush=True); o[f'{k}_{nu}_{e_}']=q
json.dump(o,open('results/check_rolling.json','w'),indent=1)
