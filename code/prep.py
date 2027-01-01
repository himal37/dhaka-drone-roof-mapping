import sys
from common import *
rgb,valid,T=grid(.05);y,z=labels(T,valid.shape,valid)
zz=np.zeros(valid.shape,'uint8')
for i,n in enumerate(['train','val','test'],1): zz[z[n]]=i
np.savez('g5.npz',rgb=rgb,valid=valid,y=y,z=zz,T=np.array(T)[:6]);print(rgb.shape)
