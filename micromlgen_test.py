# micromlgen generated C++ for OneClassSVM: compile, run, compare with scikit-learn (label convention 0 / 1)
import json, subprocess, tempfile, ctypes, glob, os
import numpy as np, sys
from sklearn.svm import OneClassSVM
from micromlgen import port
import os; D=os.environ.get('P5_DATA','data'); W=50
def series(f): return np.genfromtxt(f'{D}/{f}.csv',delimiter=',',skip_header=1,usecols=1,dtype=float)
R=[]
for name,f in dict(machine='machine_temperature_system_failure',ambient='ambient_temperature_system_failure',keyupdown='rogue_agent_key_updown').items():
    v=series(f); r=np.lib.stride_tricks.sliding_window_view(v,W).std(axis=1,ddof=1).reshape(-1,1); h=len(r)//2
    X=(r-r[:h].min(0))/(r[:h].max(0)-r[:h].min(0))
    for kern in ('linear','rbf'):
        e=OneClassSVM(kernel=kern,nu=.05,gamma=float(1/X[:h].var())).fit(X[:h]); d=tempfile.mkdtemp()
        open(d+'/m.cpp','w').write('#include <cstdint>\n#include <cmath>\nusing namespace std;\n'+port(e)+'\nextern "C" void all(float*x,long n,int*o){Eloquent::ML::Port::OneClassSVM m;for(long i=0;i<n;i++)o[i]=m.predict(x+i);}\n')
        p=subprocess.run(['g++','-O2','-shared','-fPIC','-o',d+'/m.so',d+'/m.cpp'],capture_output=True,text=True)
        if p.returncode: print(name,kern,p.stderr[:300]); continue
        x=X.astype(np.float32).ravel(); o=np.empty(len(x),np.int32)
        ctypes.CDLL(d+'/m.so').all(x.ctypes.data_as(ctypes.c_void_p),ctypes.c_long(len(x)),o.ctypes.data_as(ctypes.c_void_p))
        ref=e.predict(X); q=dict(signal=name,kernel=kern,n=len(x),code_label_0=int((o==0).sum()),code_label_1=int((o==1).sum()),src_out=int((ref==-1).sum()),mismatch_0_is_inlier=int(((o==0)!=(ref==1)).sum()),rho=float(-e.intercept_[0]))
        print(q); R.append(q)
json.dump(R,open('results/micromlgen.json','w'),indent=1)
