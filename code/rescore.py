"""Score the saved predictions again, on the draft labels and on the checked labels."""
import sys
from net import *;import json,geopandas as gpd,glob
from rasterio.features import rasterize
from rasterio.transform import Affine
CL=['not_roof','concrete','metal_sheet','construction','other_roof'];d=np.load('g5.npz');z,valid,old=d['z'],d['valid'],d['y'];T=Affine(*d['T'])
p=gpd.read_file('../labels/bosila_roofs.gpkg',layer='roof_pieces').to_crs(32646);p=p[p.geometry.notna()&~p.geometry.is_empty].copy();p['geometry']=p.geometry.make_valid()
o=np.argsort(-p.area.values);g=list(p.geometry)
def ras(v,fill):return rasterize([(g[i],v[i]) for i in o],z.shape,transform=T,fill=fill,dtype='uint8')
enc=lambda s:[CL.index(x) if x in CL else IGN for x in s.fillna('').str.strip()]
y0=ras(enc(p.label_draft),0);y0[~valid]=IGN;assert (y0==old).all(),'draft labels do not match the old grid'
y1=ras(enc(p.label),0);y1[~valid]=IGN;ck=ras([int(x=='yes') for x in p.checked],0)>0
b=box(z,3);cr=lambda v:v[b[0]:b[1],b[2]:b[3]];t=cr(z)==3;y0,y1,ck=cr(y0),cr(y1),cr(ck)
print('test px',t.sum(),'scored draft %.3f new %.3f; checked share of scored %.3f; of scored pixels both, label changed %.4f'%((t&(y0!=IGN)).sum()/t.sum(),(t&(y1!=IGN)).sum()/t.sum(),(t&ck&(y1!=IGN)).sum()/(t&(y1!=IGN)).sum(),(t&(y0!=y1)&(y0!=IGN)&(y1!=IGN)).sum()/t.sum()))
R={}
for f in sorted(glob.glob('out/r_*_on*.npy')):
    P=np.load(f);r={}
    for n,y,ok in(('draft',y0,t),('checked_labels',y1,t),('checked_pieces_only',y1,t&ck)):
        c=cm(P,y,ok);r[n]=dict(miou=float(np.nanmean(iou(c))),acc=float(100*np.trace(c)/c.sum()),iou=iou(c).tolist(),cm=c.tolist())
    R[f[6:-4]]=r
json.dump(R,open('../results/rescore.json','w'))
import collections
G=collections.defaultdict(list)
for k,r in R.items():G[k.split('_')[0]+'on'+k[-2:]].append(r)
for k,v in G.items():print(k,{n:'%.1f (%.1f-%.1f) acc %.1f'%(np.mean(a:=[r[n]['miou'] for r in v]),min(a),max(a),np.mean([r[n]['acc'] for r in v])) for n in v[0]})
print(np.round(np.mean([R[f'05_{s}_on05']['checked_labels']['iou'] for s in range(3)],0),1),np.round(np.mean([R[f'05_{s}_on05']['draft']['iou'] for s in range(3)],0),1))
