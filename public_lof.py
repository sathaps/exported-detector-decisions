# LOF is slow one window at a time: single-window runs for the 3,000 windows nearest the boundary, one batch for the rest
import json
import common
from common import *
_one=common.infer
def infer(m,X):
    so=ort.SessionOptions(); so.intra_op_num_threads=1; s=ort.InferenceSession(m.SerializeToString(),so); XF=X.astype(np.float32); L=[];S=[]
    for i in range(0,len(XF),2000): a,b=s.run(['label','scores'],{'input':XF[i:i+2000]}); L.append(a.ravel()); S.append(b.ravel())
    L=np.concatenate(L).astype(int); S=np.concatenate(S).astype(float); k=np.argsort(np.abs(S),kind='stable')[:3000]; L[k],S[k]=_one(m,X[k]); return L,S
common.infer=infer; out=[]
for k,(r,h) in public_sets().items():
    X=MinMaxScaler().fit(r[:h]).transform(r); z = MinMaxScaler().fit(r[:h]).transform(np.zeros((1, r.shape[1]))); c=check_end(k,len(X),h)
    for nu in (.01,.05,.1):
        e=make('lof',nu).fit(X[:h]); m=export(e,X.shape[1]); q,_=common.evaluate(e,m,'lof',X,h,c); q.update(ds=k,nu=nu,synth=bool(k!='skab_raw' and _one(m,z)[0][0]!=e.predict(z)[0])); out.append(q)
        json.dump(out,open('results/public_lof_skl2onnx1.20.0.json','w'),indent=1); print(k,nu,q['changed'],q['maxd'],flush=True)
