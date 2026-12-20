"""Candidate comparisons for T30. All inputs are sensor-derived or proposal geometry."""
import torch
from torch import nn
from torch.nn import functional as F

# Local and pooled scan channels plus both clearance fields. The control still
# receives incumbent and sector geometry, which can depend on upstream radio.
SCAN=[20,21,22,23,24,25,42,43]
SCAN_COLUMNS=SCAN+[i+45 for i in SCAN]+list(range(98,103))

class WideSelector(nn.Module):
    def __init__(self,mean,std):
        super().__init__()
        self.register_buffer('mean',mean)
        self.register_buffer('std',std)
        self.embed=nn.Sequential(nn.Linear(len(mean),48),nn.SiLU(),nn.Linear(48,24),nn.SiLU())
        self.location=nn.Linear(24,6)
        self.compare=nn.Sequential(nn.Linear(72,32),nn.SiLU(),nn.Linear(32,7))

    def forward(self,x):
        h=self.embed(((x-self.mean)/self.std).clamp(-5,5))
        first=h[:,:1].expand_as(h)
        diff=self.compare(torch.cat([first,h,h-first],2))
        return torch.cat([self.location(h),diff],2)

def features(x,grid,ids,candidates):
    """Rotation-invariant distances and support. No hidden coordinates."""
    pooled=F.avg_pool2d(x.unflatten(2,(24,24)),5,1,2,count_include_pad=False).flatten(2)
    i=torch.arange(len(x))[:,None]
    loc=grid[candidates]
    d=torch.cdist(grid,grid)
    post=(4*x[:,[36,44]]).softmax(2)
    mass=torch.cat([post@((r-d)*7).sigmoid() for r in (1.,2.,4.,6.)],1)
    fields=torch.cat([x,pooled,mass],1).transpose(1,2)[i,candidates]
    gap=(loc[:,:,None]-grid[ids][:,None]).norm(dim=3)
    r=loc.norm(dim=-1)
    geom=torch.stack([r,gap[:,:,1:].amin(2),gap[:,:,0],r-r[:,:1],gap[:,:,1:].amax(2)],2)
    return torch.cat([fields,geom],2)
