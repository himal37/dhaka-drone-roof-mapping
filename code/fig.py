import sys
from net import *;import json,glob,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#bbbbbb','text.color':'#191919','axes.labelcolor':'#666666','xtick.color':'#666666','ytick.color':'#666666'})
K=json.load(open('../results/rescore.json'));R=[dict(px=int(q)/100,seed=s,test={str(int(k[-2:])/100):v['checked_labels'] for k,v in K.items() if k.startswith(f'{q}_{s}_')}) for q in('05','10','15','25') for s in range(3)];S=json.load(open('out/synth0.json'))
rgb,_,_=load();px=[.05,.1,.15,.25];sl=(slice(2450,2850),slice(5050,5500))
fig=plt.figure(figsize=(12,8.6),facecolor='white');g=fig.add_gridspec(2,1,height_ratios=[1,1.45],hspace=.28,left=.07,right=.97,top=.88,bottom=.09)
t=g[0].subgridspec(1,4,wspace=.05)
for i,p in enumerate(px):
    a=fig.add_subplot(t[i]);d=rgb if p==.05 else degrade(rgb[2300:3000,4950:5650],p);a.imshow(d[sl] if p==.05 else d[150:550,100:550]);a.axis('off');a.set_title(f'{int(p*100)} cm pixels',fontsize=11)
b=g[1].subgridspec(1,2,wspace=.42,width_ratios=[1.15,1]);a=fig.add_subplot(b[0]);x=[5,10,15,25]
same=np.array([[r['test'][str(p)]['miou'] for r in sorted(R,key=lambda r:r['seed']) if r['px']==p] for p in px]);fine=np.array([[r['test'][str(p)]['miou'] for r in R if r['px']==.05] for p in px])
for v,c,l in((same,'#257de0','Taught at the same pixel size'),(fine,'#f47230','Taught only on 5 cm images')):
    m=v.mean(1);a.vlines(x,v.min(1),v.max(1),color=c,lw=1.3,alpha=.6);a.plot(x,m,color=c,lw=2,marker='o',ms=8,mec='white',mew=1.5,label=l)
    for i in range(1,4):a.annotate(f'{m[i]:.0f}',(x[i],m[i]),(9,5),textcoords='offset points',fontsize=11,fontweight='bold')
a.annotate(f'{same[0].mean():.0f}',(5,same[0].mean()),(-6,14),textcoords='offset points',fontweight='bold')
a.set(ylim=(0,75),xlim=(3.5,27.5),xticks=x,xlabel='Pixel size of the test image (cm)',ylabel='Roof map score (mean IoU, 0 to 100)');a.grid(axis='y',color='#eeeeee');a.set_axisbelow(True);a.legend(frameon=False,loc='lower left',fontsize=10)
a.set_title('Coarser images lose 3 to 7 points\nif the model is taught at that size',loc='left',fontsize=12.5,fontweight='bold')
a=fig.add_subplot(b[1]);n=['clean','blur','streak','white hole','black hole'];v=[np.mean([S[f'{p}|{k}']['inside'] for p in(5,10,15,25)]) for k in n]
a.barh(['No damage','Blur','Streaks','White holes','Black holes'],v,color=['#bbbbbb']+['#257de0']*4,height=.55);a.invert_yaxis();a.tick_params(length=0);a.spines['left'].set_visible(False)
for i,k in enumerate(v):a.text(k+1,i,f'{k:.0f}%',va='center',fontweight='bold')
a.set(xlim=(0,65),xlabel='Wrong pixels inside the damaged spots (%)');a.set_title('Artificial damage: holes hurt far more\nthan blur or streaks',loc='left',fontsize=12.5,fontweight='bold')
fig.text(.07,.95,'Bosila image quality test: result after label check',fontsize=16,fontweight='bold')
fig.text(.07,.008,'One 300 x 300 m clip. A person checked labels for about 63% of the labelled test area; the rest are unchecked drafts.\nLeft: 3 runs, thin lines show lowest to highest. Right: average of 4 models.',fontsize=8.8,color='#666666')
fig.savefig('out/fig_quality.png',dpi=160)
print(same.mean(1),fine.mean(1),v)
