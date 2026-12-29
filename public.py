import json, sys, skl2onnx
from common import *
names = sys.argv[1].split(','); out = []
for k, (r, h) in public_sets().items():
    X = MinMaxScaler().fit(r[:h]).transform(r); z = MinMaxScaler().fit(r[:h]).transform(np.zeros((1, r.shape[1]))); c = check_end(k, len(X), h)
    for nu in (.01, .05, .1):
        for nm in names:
            e = make(nm, nu).fit(X[:h]); m = export(e, X.shape[1]); q, _ = evaluate(e, m, nm, X, h, c); q.update(ds=k, nu=nu, synth=bool(k != 'skab_raw' and infer(m, z)[0][0] != e.predict(z)[0])); out.append(q)
    print(k, flush=True)
json.dump(out, open(f'results/public_{"_".join(names)}_skl2onnx{skl2onnx.__version__}.json', 'w'), indent=1)
