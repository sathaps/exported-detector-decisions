import json,glob,sys
from collections import defaultdict
def pub(files):
    R=[r for f in files for r in json.load(open(f))]; print(len(R),'detectors',sum(r['n'] for r in R),'decisions',sum(r['changed']>0 for r in R),'affected',sum(r['changed'] for r in R),'changed')
    for e in ('ocsvm_lin','ocsvm_rbf','sgd','iforest','lof'):
        q=[r for r in R if r['est']==e]
        if q: print(e,sum(r['changed']>0 for r in q),'/',len(q),{k:sum(r[k] for r in q) for k in ('changed','src_tie','src_tie_changed','exp_tie','exp_tie_changed','flips','label0','consumer_minus1','consumer_plus1')},'maxd',max(r['maxd'] for r in q),'rep',sum(r.get('repaired',0) for r in q),all(r.get('same_scores',True) for r in q),set(r.get('add_bytes') for r in q))
    for e in ('ocsvm_lin','ocsvm_rbf','lof'):
        for r in R:
            if r['est']==e and r['changed']: print(' ',e,r['ds'],r['nu'],'n',r['n'],'ch',r['changed'],'st',r['src_tie_changed'],'et',r['exp_tie_changed'],'fl',r['flips'],'tr/ck/te',r['train'],r['check'],r['test'],'rep',r.get('repaired'),'maxd %.2g'%r['maxd'])
    flags(R); return R
def flags(R):
    A=[r for r in R if r['test']>0];B=[r for r in R if r['test']==0 and r['changed']>0];C=[r for r in R if r['changed']==0]
    print('faulty',len(A),'before',len(B),'never',len(C))
    for k in ('tol3','tol4','tol6','rand','check','pool','low200','margin','decoder'): print('  ',k,[sum(r['flag'][k] for r in g) for g in (A,B,C)])
    print('   low200|margin',[sum(r['flag']['low200'] or r['flag']['margin'] for r in g) for g in (A,B,C)])
if __name__=='__main__': pub(sys.argv[1:])
