# shared helpers: data, detectors, export, one-window-at-a-time inference, repair
import warnings; warnings.filterwarnings('ignore')
import glob, os
import numpy as np, pandas as pd, onnx, onnxruntime as ort
from onnx import helper, numpy_helper
from sklearn.svm import OneClassSVM
from sklearn.linear_model import SGDOneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import MinMaxScaler
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
D = os.environ.get('P5_DATA', 'data')
NAB = dict(machine='machine_temperature_system_failure', ambient='ambient_temperature_system_failure',
           cpu='cpu_utilization_asg_misconfiguration', latency='ec2_request_latency_system_failure',
           keyhold='rogue_agent_key_hold', keyupdown='rogue_agent_key_updown')
CH = ['Accelerometer1RMS', 'Accelerometer2RMS', 'Current', 'Pressure', 'Temperature', 'Thermocouple', 'Voltage', 'Volume Flow RateRMS']
AI4I = next((p for p in (f'{D}/ai4i2020.csv', f'{D}/ai4i/esl_supplement/data/ai4i2020.csv') if os.path.exists(p)), f'{D}/ai4i2020.csv')
W = 50  # window length in samples

def nab(k): return pd.read_csv(f'{D}/{NAB[k]}.csv')['value'].values.astype(float)
def ai4i(c): return pd.read_csv(AI4I, encoding='utf-8-sig')[c].values.astype(float)
def skab():
    free = pd.read_csv(f'{D}/skab/data/anomaly-free/anomaly-free.csv', sep=';')[CH].values.astype(float)
    runs = []
    for g in ('valve1', 'valve2', 'other'):
        for f in sorted(glob.glob(f'{D}/skab/data/{g}/*.csv'), key=lambda f: int(os.path.basename(f)[:-4])):
            runs.append(pd.read_csv(f, sep=';')[CH].values.astype(float))
    return free, runs
def roll(v):  # sample standard deviation computed directly on each window; a running update leaves residues on flat windows
    v = np.asarray(v, float).reshape(len(v), -1)
    return np.stack([np.lib.stride_tricks.sliding_window_view(v[:, j], W).std(axis=1, ddof=1) for j in range(v.shape[1])], axis=1)

def public_sets():
    o = {}
    for k in NAB: r = roll(nab(k)); o[k] = (r, len(r)//2)
    r = roll(ai4i('Air temperature')); o['ai4i'] = (r, len(r)//2)
    free, runs = skab(); o['skab_raw'] = (np.vstack([free]+runs), len(free))
    f = roll(free); o['skab_roll'] = (np.vstack([f]+[roll(x) for x in runs]), len(f))
    return o
def check_end(name, n, h):  # end of the check segment
    return h+int(round((0.4*(n-h)) if name.startswith('skab') else 0.2*n))

def make(name, nu):
    return {'ocsvm_lin': lambda: OneClassSVM(kernel='linear', nu=nu), 'ocsvm_rbf': lambda: OneClassSVM(kernel='rbf', nu=nu),
            'sgd': lambda: SGDOneClassSVM(nu=nu, random_state=0),
            'iforest': lambda: IsolationForest(n_estimators=100, contamination=nu, random_state=0),
            'lof': lambda: LocalOutlierFactor(novelty=True, contamination=nu)}[name]()
def export(e, nf):
    t = [('input', FloatTensorType([None, nf]))]
    try: return convert_sklearn(e, initial_types=t)
    except Exception: return convert_sklearn(e, initial_types=t, target_opset={'': 15, 'ai.onnx.ml': 3})
def infer(m, X):  # one window per call, as on a device; equal windows are evaluated once
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    s = ort.InferenceSession(m.SerializeToString(), so); XF = X.astype(np.float32)
    U, inv = np.unique(XF, axis=0, return_inverse=True); inv = inv.ravel()
    L = np.empty(len(U), int); S = np.empty(len(U), np.float32)
    for i in range(len(U)):
        a, b = s.run(['label', 'scores'], {'input': U[i:i+1]}); L[i] = a.ravel()[0]; S[i] = b.ravel()[0]
    return L[inv], S[inv].astype(float)
def repair(model, tie):
    m = onnx.ModelProto(); m.CopyFrom(model); g = m.graph
    k = [i for i, n in enumerate(g.node) if n.op_type == 'Sign']
    if len(k) != 1: return None
    k = k[0]; x, y = g.node[k].input[0], g.node[k].output[0]
    for v, n in ((0, 'rz'), (1, 'rp'), (-1, 'rn')): g.initializer.append(numpy_helper.from_array(np.array(v, np.float32), n))
    new = [helper.make_node('Greater', [x, 'rz'], ['rc']), helper.make_node('Where', ['rc', 'rp', 'rn'], [y])] if tie < 0 else \
          [helper.make_node('Less', [x, 'rz'], ['rc']), helper.make_node('Where', ['rc', 'rn', 'rp'], [y])]
    nodes = list(g.node); nodes[k:k+1] = new; del g.node[:]; g.node.extend(nodes); onnx.checker.check_model(m); return m

def evaluate(e, m, name, X, h, c, seed=0):
    """all counts for one fitted detector; h ends training, c ends the check segment"""
    ref = np.asarray(e.predict(X)); r = np.asarray(e.decision_function(X)).ravel(); lab, s = infer(m, X); ch = lab != ref
    tie = r == 0; q = dict(est=name, n=len(X), changed=int(ch.sum()), src_tie=int(tie.sum()), src_tie_changed=int((tie & ch).sum()),
        exp_tie=int(((s == 0) & ~tie).sum()), exp_tie_changed=int(((s == 0) & ~tie & ch).sum()),
        flips=int((ch & ~tie & (s != 0)).sum()), label0=int((lab == 0).sum()), maxd=float(np.abs(r-s).max()),
        consumer_minus1=int(((lab == -1) != (ref == -1)).sum()), consumer_plus1=int(((lab == 1) != (ref == 1)).sum()), out=float((ref == -1).mean()))
    P = slice(0, c); K = slice(h, c); rng = np.random.default_rng(seed)
    U = rng.uniform(X[:h].min(0), X[:h].max(0), (10000, X.shape[1])); lu, _ = infer(m, U)
    o = np.argsort(np.abs(r[P]), kind='stable'); sd = np.abs(r-s)
    q.update(train=int(ch[:h].sum()), check=int(ch[K].sum()), test=int(ch[c:].sum()))
    q['flag'] = dict(tol3=bool((sd[K] > 1e-3).any()), tol4=bool((sd[K] > 1e-4).any()), tol6=bool((sd[K] > 1e-6).any()),
        rand=bool((lu != e.predict(U)).any()), check=bool(ch[K].any()), pool=bool(ch[P].any()), low200=bool(ch[P][o[:200]].any()),
        margin=bool(((np.abs(s-r) >= np.abs(r)) & (r != 0))[P].any()), decoder=any(n.op_type == 'Sign' for n in m.graph.node))
    rm = repair(m, 1 if name == 'sgd' else -1)
    if rm is not None:
        lr, sr = infer(rm, X); q['repaired'] = int((lr != ref).sum()); q['same_scores'] = bool(np.array_equal(sr, s))
        q['add_bytes'] = len(rm.SerializeToString())-len(m.SerializeToString())
    return q, ch
