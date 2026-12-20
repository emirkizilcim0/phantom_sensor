"""Unified endpoint distribution and per-cell clearance, hit and error estimates."""
import torch
from torch import nn
from torch.nn import functional as F
from models.walk_search import XY
from models.split_funnel import A,R

def spatial_input(x,polar):
    # Resample the upstream polar distribution into the robot's Cartesian grid.
    grid=x.new_tensor(XY)
    u=(torch.atan2(grid[:,1],grid[:,0])*(A/(2*torch.pi)))%A+.5
    v=(grid.norm(dim=1)*2-.5).clamp(0,R-1)
    uv=torch.stack([u*2/(A+1)-1,v*2/(R-1)-1],1)
    p=polar/(torch.arange(R,device=x.device)[:,None]+.5)
    prior=F.grid_sample(F.pad(p[:,None],(1,1,0,0),mode='circular'),
        uv.view(1,24,24,2).expand(len(x),-1,-1,-1),align_corners=True).flatten(2)
    prior=prior*(grid.norm(dim=1)<7)
    return torch.cat([x,((prior.clamp_min(1e-9).log()+7)/4).clamp(-3,2)],1)

def polar_logits(field):
    a=(torch.arange(A,device=field.device)+.5)*2*torch.pi/A
    r=(torch.arange(R,device=field.device)+.5)/2
    grid=torch.stack([a.cos(),a.sin()],-1)[None]*r[:,None,None]/6.9
    return F.grid_sample(field.view(-1,1,24,24),grid.expand(len(field),-1,-1,-1),align_corners=True)[:,0]+r[None,:,None].log()

class UnifiedSector(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Sequential(nn.Conv2d(45,32,1),nn.SiLU(),nn.Conv2d(32,20,1),nn.SiLU())
        self.patch=nn.Sequential(nn.Conv2d(20,16,3,padding=1),nn.SiLU(),
                                  nn.Conv2d(16,16,3,dilation=2,padding=2),nn.SiLU())
        self.global_view=nn.Sequential(nn.Conv2d(16,12,3,dilation=5,padding=5),nn.SiLU())
        self.out=nn.Sequential(nn.Conv2d(48,28,1),nn.SiLU(),nn.Conv2d(28,6,1))
    def forward(self,x):
        a=self.embed(x.unflatten(-1,(24,24)))
        b=self.patch(a)
        residual,clear,hit,near,far,err=self.out(torch.cat([a,b,self.global_view(b)],1)).flatten(2).unbind(1)
        safe=torch.logit(x[:,43].clamp(.002,.998))+clear
        position=x[:,44]*4+2*residual.tanh()+.25*F.logsigmoid(safe)
        return torch.stack([position,safe,hit,near,far,err])
