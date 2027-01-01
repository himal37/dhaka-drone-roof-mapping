import numpy as np, rasterio, geopandas as gpd
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds
from rasterio.features import rasterize
CL=['not_roof','concrete','metal_sheet','construction','other_roof'];IGN=255
CLIP='../data/bosila_clip_300m.tif';G='../labels/bosila_roofs.gpkg'
def grid(px):
    with rasterio.open(CLIP) as s:
        l,b,r,t=transform_bounds('EPSG:4326','EPSG:32646',*s.bounds)
        W,H=int((r-l)/px),int((t-b)/px);T=from_origin(l,t,px,px)
        with WarpedVRT(s,src_crs='EPSG:4326',crs='EPSG:32646',transform=T,width=W,height=H,resampling=Resampling.average if px>.0406 else Resampling.bilinear,add_alpha=True) as v:a=v.read()
    return np.moveaxis(a[:3],0,-1),a[3]>0,T
def labels(T,shape,valid):
    p=gpd.read_file(G,layer='roof_pieces').to_crs(32646);b=gpd.read_file(G,layer='blocks').to_crs(32646)
    p=p[p.geometry.notna()&~p.geometry.is_empty].copy();p['geometry']=p.geometry.make_valid()
    code=[CL.index(x) if x in CL else IGN for x in p.label.fillna('').str.strip()]
    o=np.argsort(-p.area.values);g=list(p.geometry)
    y=rasterize([(g[i],code[i]) for i in o],shape,transform=T,fill=0,dtype='uint8');y[~valid]=IGN
    z={n:rasterize(b.geometry[b.name_==n],shape,transform=T,dtype='uint8').astype(bool) for n in['train','val','test']}
    return y,z
