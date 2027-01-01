import sys
import numpy as np,torch,segmentation_models_pytorch as smp,torch.nn.functional as F
N=5;IGN=255
M=np.array([.485,.456,.406],'f4');S=np.array([.229,.224,.225],'f4')
def load():
    d=np.load('g5.npz');return d['rgb'],d['y'],d['z']
def degrade(rgb,px):
    """average to px metres, then bring back to the 5 cm grid, so size of scene and labels stay the same"""
    if px==.05:return rgb
    t=torch.from_numpy(rgb.copy()).permute(2,0,1)[None].float();h,w=rgb.shape[:2];k=.05/px
    s=F.interpolate(t,size=(round(h*k),round(w*k)),mode='area')
    return F.interpolate(s,size=(h,w),mode='bilinear',align_corners=False)[0].permute(1,2,0).round().clamp(0,255).byte().numpy()
def norm(x):return ((x.astype('f4')/255)-M)/S
def make():
    m=smp.Unet('resnet34',encoder_weights=None,classes=N);sd=torch.load('../weights/r34z.pth',weights_only=True,map_location='cpu')
    m.encoder.load_state_dict(sd)
    return m.to(memory_format=torch.channels_last)
def ac():return torch.autocast('cpu',dtype=torch.bfloat16)
def predict(m,img,box,C=512):
    a0,a1,b0,b1=box;sub=img[a0:a1,b0:b1];h,w=sub.shape[:2];P=np.zeros((N,h,w),'f4');m.eval();st=C//2
    c=[(i,j) for i in sorted({*range(0,h-C+1,st),h-C}) for j in sorted({*range(0,w-C+1,st),w-C})]
    for k in range(0,len(c),4):
        q=torch.from_numpy(np.stack([sub[i:i+C,j:j+C] for i,j in c[k:k+4]])).permute(0,3,1,2).contiguous(memory_format=torch.channels_last)
        with torch.no_grad(),ac():o=m(q)
        o=o.float().softmax(1).numpy()
        for (i,j),v in zip(c[k:k+4],o):P[:,i:i+C,j:j+C]+=v
    return P.argmax(0).astype('u1')
def box(z,v):
    a,b=np.nonzero(z==v);return a.min(),a.max()+1,b.min(),b.max()+1
def cm(p,y,ok):
    ok=ok&(y!=IGN);return np.bincount(y[ok].astype(int)*N+p[ok],minlength=N*N).reshape(N,N)
def iou(c):
    t=np.diag(c);d=c.sum(0)+c.sum(1)-t;return np.where(c.sum(1)>0,100*t/np.maximum(d,1),np.nan)
