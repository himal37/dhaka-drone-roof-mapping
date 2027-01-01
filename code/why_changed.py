"""Effect of each label change on the scores. Needs g5_draft.npz: the grid made from the draft labels."""
import sys;sys.path.insert(0,'../code')
from net import *
d=np.load('g5.npz');o=np.load('g5_draft.npz');z=d['z'];b=box(z,3);cr=lambda v:v[b[0]:b[1],b[2]:b[3]]
y0,y1,t=cr(o['y']),cr(d['y']),cr(z)==3
ua=np.where(y0==IGN,y1,y0)          # only unclear pieces resolved
ch=np.where((y0!=IGN),y1,IGN)       # only the changed labels
for q in('05','10','15','25'):
    P=[np.load(f'out/r_{q}_{s}_on{q}.npy') for s in range(3)]
    print(q,*[round(np.mean([np.nanmean(iou(cm(p,y,t))) for p in P]),1) for y in(y0,ua,ch,y1)],flush=True)
