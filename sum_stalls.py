import json
from summarize import flags
R=json.load(open('results/stalls.json')); print(len(R),sum(r['n'] for r in R),'affected',sum(r['changed']>0 for r in R),'changed',sum(r['changed'] for r in R))
for kind in ('none','quant','stall'):
    for e in ('ocsvm_lin','ocsvm_rbf','sgd','iforest'):
        q=[r for r in R if r['kind']==kind and r['est']==e]
        print(kind,e,len(q),'aff',sum(r['changed']>0 for r in q),{k:sum(r[k] for r in q) for k in ('changed','src_tie','src_tie_changed','exp_tie_changed','flips','zero_changed')},'rep',sum(r.get('repaired',0) for r in q))
for b in (6,8,10): print('quant',b,sum(r['changed'] for r in R if r['kind']=='quant' and r['bits']==b))
print('stalls with group change:')
for r in R:
    if r['kind']=='stall' and r['zero_changed']: print({k:r[k] for k in ('est','sig','length','frac','seed','zero','zero_train','h','zero_test','zero_changed','zero_changed_test','r_zero','s_zero','synth','src_tie','changed','test')},'rep',r.get('repaired'),r['flag'])
print('other zero changes',[(r['est'],r['sig'],r['kind'],r['zero'],r['zero_changed']) for r in R if r['kind']!='stall' and r['zero_changed']])
print('synth flagged',[(r['est'],r['sig'],r['kind'],r['zero_changed']) for r in R if r['synth']])
print('changed outside stalled windows',sum(r['changed']-r['zero_changed'] for r in R if r['kind']=='stall'),'none x8',8*sum(r['changed'] for r in R if r['kind']=='none'))
q=[r for r in R if r['est']=='iforest' and r['kind']=='stall' and r['r_zero']==0]; print('IF stalled det with group exactly at threshold',len(q),'src ties',sum(r['src_tie'] for r in R if r['est']=='iforest' and r['kind']=='stall'))
flags(R)
print('missed by replay',[(r['est'],r['sig'],r['kind'],r['bits'],r['test'],r['flag']['low200'],r['flag']['margin']) for r in R if r['test'] and not r['flag']['pool']])
print('missed by low200',[(r['est'],r['sig'],r['kind'],r['test'],r['flag']['margin']) for r in R if r['test'] and not r['flag']['low200']])
A=[r for r in R if r['test']]; print('test-segment changes',sum(r['test'] for r in A))
