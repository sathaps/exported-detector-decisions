# training order, m2cgen C code, micromlgen C++ code, latency
import json, subprocess, time, ctypes, tempfile, sys, resource
sys.setrecursionlimit(1000000)
from common import *
import m2cgen
R = {}; S = public_sets()
R['order'] = {}
for k in ('keyupdown', 'keyhold'):
    r, h = S[k]; X = MinMaxScaler().fit(r[:h]).transform(r)
    for nu in (.05, .1):
        t = []
        for sd in range(20):
            e = OneClassSVM(kernel='linear', nu=nu).fit(X[:h][np.random.default_rng(sd).permutation(h)]); t.append(int((e.decision_function(X) == 0).sum()))
        R['order'][f'{k}_{nu}'] = t
r, h = S['keyupdown']; X = MinMaxScaler().fit(r[:h]).transform(r); e = OneClassSVM(kernel='linear', nu=.05).fit(X[:h])
R['keyupdown_model'] = dict(w=float(e.coef_[0, 0]), rho=float(-e.intercept_[0]), zero_share_train=float((r[:h] == 0).mean()), ties=int((e.decision_function(X) == 0).sum()))
# C code for all 54 one-class SVM detectors, double precision
tot = n = sgn = tie = 0; md = 0.
def ccode(e):  # m2cgen recurses once per support vector
    import threading; o = {}; threading.stack_size(1024*1024*1024)
    t = threading.Thread(target=lambda: o.update(c=m2cgen.export_to_c(e))); t.start(); t.join(); return o['c']
for k, (r, h) in S.items():
    X = MinMaxScaler().fit(r[:h]).transform(r)
    for nu in (.01, .05, .1):
        for nm in ('ocsvm_lin', 'ocsvm_rbf'):
            e = make(nm, nu).fit(X[:h]); d = tempfile.mkdtemp(); open(d+'/m.c', 'w').write(ccode(e)+
              '\nvoid all(double*x,long n,int p,double*o){for(long i=0;i<n;i++)o[i]=score(x+i*p);}\n')
            subprocess.run(['gcc', '-O2', '-shared', '-fPIC', '-o', d+'/m.so', d+'/m.c', '-lm'], check=True); L = ctypes.CDLL(d+'/m.so')
            XX = np.ascontiguousarray(X); o = np.empty(len(X)); L.all(XX.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ctypes.c_long(len(X)), ctypes.c_int(X.shape[1]), o.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
            ref = e.predict(X); df = e.decision_function(X); n += len(X); md = max(md, np.abs(o-df).max()); tot += int((np.where(o > 0, 1, -1) != ref).sum()); sgn += int((np.sign(o) != ref).sum()); tie += int((df == 0).sum())
R['m2cgen'] = dict(decisions=n, max_diff=float(md), changed_libsvm_rule=tot, changed_sign_rule=sgn, source_ties=tie); print(R, flush=True)
r, h = S['machine']; X = MinMaxScaler().fit(r[:h]).transform(r); R['latency'] = {}
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
for nm in ('ocsvm_lin', 'ocsvm_rbf'):
    e = make(nm, .05).fit(X[:h]); m = export(e, 1)
    for tag, g in (('exported', m), ('repaired', repair(m, -1))):
        s = ort.InferenceSession(g.SerializeToString(), so); XF = X.astype(np.float32); t = []
        for i in range(20000):
            x = {'input': XF[i:i+1]}; a = time.perf_counter_ns(); s.run(['label'], x); t.append(time.perf_counter_ns()-a)
        R['latency'][nm+'_'+tag] = [float(np.percentile(t, p)/1000) for p in (50, 99)]
json.dump(R, open('results/order_code.json', 'w'), indent=1); print(R['latency'])
