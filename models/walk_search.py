"""Single-listen spatial network for the Pygame simulator. All coordinates in the SLAM map axes."""
import numpy as np
import torch
from torch import nn
from simulation.lidar_conditions import beam_dirs

AXIS=(np.arange(24,dtype=np.float32)-11.5)*.60
XY=np.stack(np.meshgrid(AXIS,AXIS),-1).reshape(-1,2)

def scan_map(dists,heading):
    """Cleaned RPLIDAR millimetres. Unknown cells and missing beams stay unmarked."""
    r=np.asarray(dists,float)/1000.
    good=(r>.12)&np.isfinite(r)
    u=beam_dirs(heading)[good]
    r=r[good]
    t=np.arange(.12,12.,.075)[:,None]
    def count(xy):
        ij=np.floor(xy/.15+48).astype(int)
        ix,iy=ij[((ij>=0)&(ij<96)).all(1)].T
        return np.bincount(iy*96+ix,minlength=96**2).reshape(96,96)
    free=count((t[:,:,None]*u)[t<r])
    hit=count((u*r[:,None])[r<11.9])
    occ=(hit>0)&(hit*3>=free)
    return np.stack([occ,(free>0)&~occ]).astype(np.float32)

class SearchHeatmap(nn.Module):
    """Predict hidden density and the chance that a 2 m region centred here covers the target."""
    def __init__(self):
        super().__init__()
        self.register_buffer('coords',torch.tensor(XY.T.copy()/7.).reshape(1,2,24,24))
        layers=[]
        for i,d in enumerate((1,1,2,3,1)):
            layers.extend([nn.Conv2d(4 if i==0 else 16,16,3,padding=d,dilation=d,bias=False),
                           nn.GroupNorm(4,16),nn.SiLU()])
        self.net=nn.Sequential(*layers,nn.Conv2d(16,3,1))
    def forward(self,x):
        z=nn.functional.avg_pool2d(x,4)
        return self.net(torch.cat([z,self.coords.expand(len(x),-1,-1,-1)],1)).flatten(2)

def regions(scores):
    """Non-maximum suppression for displaying three distinct search areas, in rank order."""
    z=np.array(scores,copy=True)
    picks=[]
    for _ in range(3):
        i=z.argmax(1)
        picks.append(i)
        z[((XY[None]-XY[i,None])**2).sum(-1)<2.4**2]=-np.inf
    return np.stack(picks,1)
