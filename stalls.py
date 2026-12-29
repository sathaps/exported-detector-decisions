# stall and quantization study: 5 signals x 12 conditions x 4 estimators = 240 detectors, nu = 0.05
import json
from common import *
from numpy.lib.stride_tricks import sliding_window_view as sw
def feat(codes): return sw(codes, W).std(axis=1, ddof=1).reshape(-1, 1)
free, runs = skab()
SIG = {'machine': [nab('machine')], 'ai4i_air': [ai4i('Air temperature')], 'ai4i_process': [ai4i('Process temperature')],
       'skab_pressure': [free[:, 3]]+[x[:, 3] for x in runs], 'skab_temperature': [free[:, 4]]+[x[:, 4] for x in runs]}
def adc(parts, bits):
    lo = min(p.min() for p in parts); hi = max(p.max() for p in parts); return [np.round((p-lo)/(hi-lo)*(2**bits-1)) for p in parts]
def stall(parts, length, frac, seed):
    rng = np.random.default_rng(seed); parts = [p.copy() for p in parts]; mask = [np.zeros(len(p), bool) for p in parts]
    size = np.array([len(p) for p in parts]); need = frac*size.sum(); done = 0
    while done < need:
        i = rng.choice(len(parts), p=size/size.sum()); a = rng.integers(0, len(parts[i])-length)
        if mask[i][a:a+length].any(): continue
        parts[i][a:a+length] = parts[i][a]; mask[i][a:a+length] = True; done += length
    return parts
CONDS = [('none', 12, 0, 0, 0)]+[('quant', b, 0, 0, 0) for b in (6, 8, 10)]+[('stall', 12, L, f, s) for L in (100, 300) for f in (.02, .10) for s in (1, 2)]
if __name__ == '__main__':
    out = []
    for sig, parts in SIG.items():
        for kind, bits, L, f, seed in CONDS:
            p = adc(parts, bits); p = stall(p, L, f, seed) if kind == 'stall' else p
            F = [feat(x) for x in p]; r = np.vstack(F); h = len(F[0]) if len(F) > 1 else len(r)//2
            X = MinMaxScaler().fit(r[:h]).transform(r); c = check_end('skab' if len(F) > 1 else sig, len(X), h); zero = r.ravel() == 0
            for nm in ('ocsvm_lin', 'ocsvm_rbf', 'sgd', 'iforest'):
                e = make(nm, .05).fit(X[:h]); m = export(e, 1); q, ch = evaluate(e, m, nm, X, h, c)
                z = MinMaxScaler().fit(r[:h]).transform([[0.]]); lz, sz = infer(m, z)
                q.update(sig=sig, kind=kind, bits=bits, length=L, frac=f, seed=seed, zero=int(zero.sum()), zero_train=int(zero[:h].sum()), h=h,
                         zero_changed=int((ch & zero).sum()), zero_test=int(zero[c:].sum()), zero_changed_test=int((ch & zero)[c:].sum()),
                         r_zero=float(np.ravel(e.decision_function(z))[0]), s_zero=float(sz[0]), synth=bool(lz[0] != e.predict(z)[0])); out.append(q)
        print(sig, flush=True)
    json.dump(out, open('results/stalls.json', 'w'), indent=1)
