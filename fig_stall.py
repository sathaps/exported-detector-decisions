# data for the stall example figure
from common import *; from stalls import *
p=adc(SIG['skab_pressure'],12); q=stall(p,100,.10,2); F=[feat(x) for x in q]; r=np.vstack(F); h=len(F[0]); s=MinMaxScaler().fit(r[:h]); X=s.transform(r)
e=make('iforest',.05).fit(X[:h]); m=export(e,1)
# find a run with exactly one interior stall
for k in range(1,len(q)):
    z=(F[k].ravel()==0); d=np.flatnonzero(np.diff(np.r_[0,z.astype(int),0]))
    if len(d)==2 and d[0]>200 and d[1]<len(z)-200: break
XX=s.transform(F[k]); l,sc=infer(m,XX); np.savez('results/fig_stall.npz',sig=q[k],raw=p[k],feat=F[k],src=e.decision_function(XX),lab_src=e.predict(XX),lab_exp=l,s_exp=sc)
print(k,len(q[k]),d,(l!=e.predict(XX)).sum())
