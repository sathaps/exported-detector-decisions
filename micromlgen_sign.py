# does correcting the sign of the kernel sum restore the source decision?
import re, subprocess, tempfile, ctypes, json
import numpy as np
from sklearn.svm import OneClassSVM
from micromlgen import port
import os; D=os.environ.get('P5_DATA','data'); O=[]
for f in ('machine_temperature_system_failure','ambient_temperature_system_failure','rogue_agent_key_updown'):
    v=np.genfromtxt(f'{D}/{f}.csv',delimiter=',',skip_header=1,usecols=1); r=np.lib.stride_tricks.sliding_window_view(v,50).std(axis=1,ddof=1).reshape(-1,1); h=len(r)//2; X=(r-r[:h].min(0))/(r[:h].max(0)-r[:h].min(0))
    for kern in ('linear','rbf'):
        e=OneClassSVM(kernel=kern,nu=.05,gamma=float(1/X[:h].var())).fit(X[:h]); src=port(e); fix,n=re.subn(r'(float decision = \S+) - \(',r'\1 + (',src); assert n==1
        d=tempfile.mkdtemp(); open(d+'/m.cpp','w').write('#include <cstdint>\n#include <cmath>\nusing namespace std;\n'+fix+'\nextern "C" void all(float*x,long n,int*o){Eloquent::ML::Port::OneClassSVM m;for(long i=0;i<n;i++)o[i]=m.predict(x+i);}\n')
        subprocess.run(['g++','-O2','-shared','-fPIC','-o',d+'/m.so',d+'/m.cpp'],check=True,capture_output=True); x=X.astype(np.float32).ravel(); o=np.empty(len(x),np.int32)
        ctypes.CDLL(d+'/m.so').all(x.ctypes.data_as(ctypes.c_void_p),ctypes.c_long(len(x)),o.ctypes.data_as(ctypes.c_void_p)); ref=e.predict(X)
        O.append(dict(series=f,kernel=kern,n=len(x),label1=int((o==1).sum()),differs=int(((o==0)!=(ref==1)).sum()))); print(O[-1],flush=True)
json.dump(O,open('results/micromlgen_sign.json','w'),indent=1)
