# the same roof pixels, clean and damaged on purpose
import sys
from net import *;import json;from scipy.ndimage import gaussian_filter,uniform_filter1d
seed=int(sys.argv[1]) if len(sys.argv)>1 else 0
torch.set_num_threads(4);rgb,y,z=load();b=box(z,3);cr=lambda v:v[b[0]:b[1],b[2]:b[3]];from smear import mask
im=cr(rgb);Y=cr(y);ok=(cr(z)==3)&(Y!=IGN)&~cr(mask());h,w=Y.shape;yy,xx=np.mgrid[:h,:w]
r0=30 # 1.5 m radius discs, every 8 m
cy=np.arange(80,h,160);cx=np.arange(80,w,160);dm=np.zeros((h,w),bool);rg=np.zeros((h,w),bool);rng=np.random.default_rng(1)
for i in cy:
    for j in cx:
        a,c=i+rng.integers(-30,31),j+rng.integers(-30,31);s=(slice(max(a-80,0),a+80),slice(max(c-80,0),c+80));q=(yy[s]-a)**2+(xx[s]-c)**2
        dm[s]|=q<r0*r0;rg[s]|=q<(r0+20)**2
rg&=~dm
g=im.astype('f4');B=np.stack([gaussian_filter(g[...,k],8) for k in range(3)],-1);U=uniform_filter1d(g,60,axis=1)
V={'clean':im}
for n,v in(('blur',B),('streak',U),('white hole',np.full_like(g,255)),('black hole',np.zeros_like(g))):
    t=im.copy();t[dm]=v[dm].astype('u1');V[n]=t
R={}
for px in(5,10,15,25):
    m=make();m.load_state_dict(torch.load(f'out/r_{px:02d}_{seed}.pt',weights_only=True));base=None
    for n,v in V.items():
        P=predict(m,norm(degrade(v,px/100)),(0,h,0,w));e=P!=Y
        R[f'{px}|{n}']=dict(inside=100*e[ok&dm].mean(),ring=100*e[ok&rg].mean(),per_class={str(c):100*e[ok&dm&(Y==c)].mean() for c in range(5)});print(px,n,round(R[f'{px}|{n}']['inside'],1),round(R[f'{px}|{n}']['ring'],1),flush=True)
json.dump(R,open(f'out/synth{seed}.json','w'))
