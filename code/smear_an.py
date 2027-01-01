import sys
from net import *;import glob,json;from scipy.ndimage import distance_transform_edt as edt;from smear import idmap
_,y,z=load();b=box(z,3);cr=lambda v:v[b[0]:b[1],b[2]:b[3]]
y=cr(y);ok=(cr(z)==3)&(y!=IGN);sm=cr(idmap())
e=np.zeros(y.shape,bool);d=y[1:]!=y[:-1];e[1:]|=d;e[:-1]|=d;d=y[:,1:]!=y[:,:-1];e[:,1:]|=d;e[:,:-1]|=d
D=edt(~e)*.05;bi=np.digitize(D,[.25,.5,1,2]);st=y.clip(0,4)*5+bi;rng=np.random.default_rng(0)
def an(P):
    er=P!=y;c=ok&(sm==0);n=np.bincount(st[c],minlength=25);k=np.bincount(st[c],er[c],25);rate=k/np.maximum(n,1)
    s=ok&(sm>0);ids=np.unique(sm[s]);T=np.array([(( er&s&(sm==i)).sum(),rate[st[s&(sm==i)]].sum(),(s&(sm==i)).sum()) for i in ids])
    f=lambda t:(100*t[:,0].sum()/t[:,2].sum(),100*t[:,1].sum()/t[:,2].sum())
    bs=[np.subtract(*f(T[rng.integers(len(T),size=len(T))])) for _ in range(2000)]
    a,m=f(T);return dict(err_damaged=a,err_matched_clean=m,diff=a-m,ci=np.percentile(bs,[2.5,97.5]).tolist(),err_all_clean=100*er[c].mean(),zones=len(ids))
R={}
for f in sorted(glob.glob('out/r_*_on*.npy')):
    n=f.split('/')[-1][2:-4];px,seed,on=n.split('_')
    if on=='on'+px:R[n]=an(np.load(f));print(n,{k:np.round(v,1) for k,v in R[n].items()},flush=True)
json.dump(R,open('out/smear.json','w'))
