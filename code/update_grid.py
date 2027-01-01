"""Put the checked labels on the 5 cm grid without reading the drone image again."""
from common import *
from rasterio.transform import Affine
d=dict(np.load('g5.npz'));y,_=labels(Affine(*d['T']),d['valid'].shape,d['valid']);print('changed px',(y!=d['y']).sum(),'outside test',((y!=d['y'])&(d['z']!=3)).sum());d['y']=y;np.savez('g5.npz',**d)
