"""Angularly equivariant walker posterior for two complementary search sectors."""
import torch
from torch import nn
from torch.nn import functional as F

A,R=72,14
def polar_features(x):
    a=(torch.arange(A,device=x.device)+.5)*(2*torch.pi/A)
    r=(torch.arange(R,device=x.device)+.5)/2
    grid=torch.stack([a.cos(),a.sin()],-1)[None]*r[:,None,None]/6.9
    sample=F.grid_sample(x.unflatten(2,(24,24)),grid.expand(len(x),-1,-1,-1),align_corners=True)
    return torch.cat([sample,(r/7)[None,None,:,None].expand(len(x),1,R,A)],1)

class PolarNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.start=nn.Sequential(nn.Conv2d(45,20,1),nn.SiLU(),nn.Conv2d(20,12,1),nn.SiLU())
        self.local=nn.Conv2d(12,12,3,padding=(1,0))
        self.near=nn.Conv2d(12,10,3,padding=(2,0),dilation=(2,3))
        self.out=nn.Sequential(nn.Conv2d(34,16,1),nn.SiLU(),nn.Conv2d(16,1,1))
    def forward(self,x):
        h=self.start(x)
        n=F.silu(self.local(F.pad(h,(1,1,0,0),mode='circular')))
        c=F.silu(self.near(F.pad(n,(3,3,0,0),mode='circular')))
        return self.out(torch.cat([h,n,c],1))[:,0]+x[:,36]*4+x[:,44].log()
