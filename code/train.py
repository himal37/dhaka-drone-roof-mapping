import sys
from net import *;import time,json,os,copy
STEPS,C,B=700,512,4
rgb,y,z=load();X={px:norm(degrade(rgb,px)) for px in(.05,.10,.15,.25)}
a0,a1,b0,b1=box(z,1);ty=np.where(z==1,y,IGN);cen=[np.flatnonzero((ty==c).ravel()) for c in range(N)];W=y.shape[1]
vb,tb=box(z,2),box(z,3)
def crop(v,b):return v[b[0]:b[1],b[2]:b[3]]
def run(px,seed):
    f=f'out/r_{int(px*100):02d}_{seed}'
    if os.path.exists(f+'.json'):return
    rng=np.random.default_rng(seed);torch.manual_seed(seed);img=X[px];m=make()
    o=torch.optim.AdamW(m.parameters(),1e-3,weight_decay=1e-2);s=torch.optim.lr_scheduler.OneCycleLR(o,1e-3,total_steps=STEPS)
    best=(-1,None,0);t=time.time()
    for e in range(1,STEPS+1):
        m.train();A,Q=[],[]
        for _ in range(B):
            cy,cx=divmod(int(rng.choice(cen[rng.integers(N)])),W)
            i=int(np.clip(cy-rng.integers(C),a0,a1-C));j=int(np.clip(cx-rng.integers(C),b0,b1-C));p,q=img[i:i+C,j:j+C],ty[i:i+C,j:j+C]
            k=rng.integers(4);p,q=np.rot90(p,k),np.rot90(q,k)
            if rng.random()<.5:p,q=p[:,::-1],q[:,::-1]
            A.append(p*rng.uniform(.85,1.15)+rng.uniform(-.2,.2));Q.append(q)
        x=torch.from_numpy(np.stack(A).astype('f4')).permute(0,3,1,2).contiguous(memory_format=torch.channels_last);q=torch.from_numpy(np.stack(Q).astype('i8'))
        with ac():l=F.cross_entropy(m(x).float(),q,ignore_index=IGN)
        o.zero_grad();l.backward();o.step();s.step()
        if e>=300 and e%100==0:
            v=np.nanmean(iou(cm(predict(m,img,vb),crop(y,vb),crop(z,vb)==2)));
            if v>best[0]:best=(v,copy.deepcopy(m.state_dict()),e)
    m.load_state_dict(best[1]);r=dict(px=px,seed=seed,val=float(best[0]),step=best[2],test={})
    for q in(X if px==.05 else [px]):   # the 5 cm model is also tried on coarser images it was not trained on
        P=predict(m,X[q],tb);np.save(f+f'_on{int(q*100):02d}.npy',P);c=cm(P,crop(y,tb),crop(z,tb)==3);r['test'][str(q)]=dict(miou=float(np.nanmean(iou(c))),iou=iou(c).tolist(),cm=c.tolist())
    if seed==0:torch.save(best[1],f+'.pt')
    json.dump(r,open(f+'.json','w'));print(px,seed,'val',round(best[0],1),{k:round(v['miou'],1) for k,v in r['test'].items()},round(time.time()-t),'s',flush=True)
for seed in(0,1,2):
    for px in(.05,.10,.15,.25):run(px,seed)
