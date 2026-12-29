import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
INK,NAVY,SLATE,TEAL,AMBER,RED='#14181B','#12355B','#4A5B68','#1F6F5C','#C77B1F','#A83A2A'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'axes.linewidth':.6,'axes.edgecolor':SLATE,'xtick.major.width':.6,'ytick.major.width':.6})
W=3.42
# Fig 1
f,a=plt.subplots(figsize=(W,2.0)); a.set_xlim(-.5,100); a.set_ylim(0,58); a.axis('off')
def box(x,y,w,h,t,fc,ec,ls='-'): a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1.5',fc=fc,ec=ec,lw=.7,ls=ls)); a.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=6.6,color=INK,linespacing=1.25)
def arr(p,q,**k): a.annotate('',xy=q,xytext=p,arrowprops=dict(arrowstyle='-|>',lw=.7,color=SLATE,shrinkA=0,shrinkB=0,mutation_scale=7,**k))
a.text(0,55.5,'Training environment (Python)',color=NAVY,fontsize=7,weight='bold',va='center'); a.text(0,26.5,'Edge device (C# or C++)',color=TEAL,fontsize=7,weight='bold',va='center')
for y,fc,ec,T in ((37,'#E8EEF4',NAVY,('window\nfeatures','score\n(double precision)','rule of the\nestimator','label\n+1 or −1')),(6,'#E6F1ED',TEAL,('window\nfeatures','score\n(single precision)','decoder of\nthe export','label\n+1, −1 or 0'))):
    X=(0,20,55,81); Wd=(15,29,20,18.5)
    for x,w,t in zip(X,Wd,T): box(x,y,w,14,t,fc,ec)
    for i in range(3): arr((X[i]+Wd[i],y+7),(X[i+1],y+7))
for x,n in ((49,'2'),(75,'1')):
    a.text(x,20,n,ha='center',va='center',color='white',fontsize=6.5,weight='bold',bbox=dict(boxstyle='circle,pad=0.25',fc=AMBER,ec='none'))
a.text(0,0,'1  tie decoded differently      2  score rounded to zero or across it',fontsize=6.6,color=INK,va='center')
f.subplots_adjust(0.01,0.03,.99,.99); f.savefig('fig1.png',dpi=400); plt.close(f)
# Fig 2
R=json.load(open('results/public_ocsvm_lin_ocsvm_rbf_sgd_iforest_skl2onnx1.20.0.json'))
N=[('NAB machine temp.','machine'),('NAB ambient temp.','ambient'),('NAB CPU use','cpu'),('NAB request latency','latency'),('NAB key hold','keyhold'),('NAB key up-down','keyupdown'),('AI4I air temp.','ai4i'),('SKAB raw, 8 ch.','skab_raw'),('SKAB rolling std, 8 ch.','skab_roll')]
L=['Field heartbeat trace']; T=[650]; F=[0]
for n,k in N:
    q=[r for r in R if r['ds']==k and r['est'].startswith('ocsvm')]; L.append(n); T.append(sum(r['src_tie_changed']+r['exp_tie_changed'] for r in q)); F.append(sum(r['flips'] for r in q))
print(list(zip(L,T,F)))
f,a=plt.subplots(figsize=(W,2.15)); y=np.arange(len(L))[::-1]
for off,V,c,h,lab in ((.19,T,AMBER,'','score exactly zero (tie)'),(-.19,F,NAVY,'////','sign flip')):
    a.barh(y+off,[max(v,.0) for v in V],.34,left=0,color=c,hatch=h,edgecolor='white',lw=.3,label=lab)
    for yy,v in zip(y+off,V):
        if v: a.text(v*1.12,yy,f'{v:,}',va='center',fontsize=6,color=INK)
for yy,t,g in zip(y,T,F):
    if t+g==0: a.text(.62,yy,'none',va='center',fontsize=6,color=SLATE)
a.set_xscale('log'); a.set_xlim(.5,20000); a.set_xticks([1,10,100,1000,10000]); a.set_xticklabels(['1','10','100','1,000','10,000']); a.minorticks_off()
a.set_yticks(y); a.set_yticklabels(L,fontsize=6.6); a.set_xlabel('changed decisions (log scale)',fontsize=6.8)
for s in ('top','right'): a.spines[s].set_visible(False)
a.legend(frameon=False,fontsize=6.4,loc='lower right',bbox_to_anchor=(1.02,.0)); f.tight_layout(pad=.3); f.savefig('fig2.png',dpi=400); plt.close(f)
# Fig 3
Z=np.load('results/fig_stall.npz'); s=Z['sig']; n=len(Z['src']); t=np.arange(len(s)); tw=np.arange(49,49+n); lo,hi=400,700; zz=Z['feat'].ravel()==0; k=np.flatnonzero(zz)+49
f,A=plt.subplots(3,1,figsize=(W,2.55),sharex=True,gridspec_kw=dict(height_ratios=(1,1.15,.75),hspace=.22))
a=A[0]; a.plot(t,s,color=NAVY,lw=.7); a.set_ylabel('pressure\n(ADC code)',fontsize=6.4)
b=A[1]; b.plot(tw,Z['src'],color=TEAL,lw=.8); b.axhline(0,color=SLATE,lw=.6,ls='--'); b.set_ylabel('source\nscore',fontsize=6.4)
c=A[2]; c.step(tw,Z['lab_src'],color=TEAL,lw=1.0,where='mid',label='source'); c.step(tw,Z['lab_exp'],color=RED,lw=1.0,ls=(0,(3,1.2)),where='mid',label='exported')
c.set_yticks([-1,1]); c.set_yticklabels(['−1','+1']); c.set_ylim(-1.6,1.6); c.set_ylabel('label',fontsize=6.4); c.set_xlabel('sample',fontsize=6.8)
for a in A:
    a.axvspan(k[0],k[-1],color=AMBER,alpha=.16,lw=0); a.set_xlim(lo,hi); a.tick_params(labelsize=6)
    for q in ('top','right'): a.spines[q].set_visible(False)
A[0].text((k[0]+k[-1])/2,.93,'stalled windows',transform=A[0].get_xaxis_transform(),ha='center',va='top',fontsize=6,color=INK)
m=(t>=lo)&(t<=hi); A[0].set_ylim(s[m].min()-60,s[m].max()+ (s[m].max()-s[m].min())*.35+60)
c.legend(frameon=False,fontsize=6.2,ncol=1,loc='center left',bbox_to_anchor=(.74,.5)); f.align_ylabels(A); f.subplots_adjust(.185,.135,.965,.985); f.savefig('fig3.png',dpi=400)
print(n,k[0],k[-1],s.min(),s.max())
