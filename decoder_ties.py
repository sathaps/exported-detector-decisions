# label at an exact tie for each estimator, source against export (Table I)
import sys, json, sklearn, skl2onnx
from common import *
X=np.random.default_rng(0).random((200,1)).astype(np.float32).astype(float); o={}
for n in ('ocsvm_lin','sgd','iforest','lof'):
    e=make(n,.05).fit(X)
    if n=='ocsvm_lin': e=make(n,.5).fit(np.r_[np.zeros((150,1)),X[:50]]); x=np.zeros((1,1))
    if n=='sgd': e.coef_=np.zeros_like(e.coef_); e.offset_=np.zeros(1); x=X[:1]
    if n in ('iforest','lof'):
        best=None
        for x in X[:200].reshape(-1,1,1):
            e.offset_=float(e.score_samples(x)[0]); l,s=infer(export(e,1),x)
            if s[0]==0: break
    l,s=infer(export(e,1),x); o[n]=dict(src_score=float(np.ravel(e.decision_function(x))[0]),src_label=int(e.predict(x)[0]),exp_score=float(s[0]),exp_label=int(l[0])); print(skl2onnx.__version__,n,o[n],flush=True)
json.dump(o,open(f'results/decoder_ties_{skl2onnx.__version__}.json','w'),indent=1)
