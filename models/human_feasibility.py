"""Learned scene extent and human clearance. Inputs are registered partial scans only."""
import torch
from torch import nn
from models.walk_search import XY

class HumanFeasibility(nn.Module):
    def __init__(self,radial=False):
        super().__init__()
        self.radial=radial
        self.register_buffer('xy',torch.tensor(XY.T.copy()/7).view(1,2,24,24))
        if radial:
            self.distance=nn.Sequential(nn.Conv2d(1,24,1),nn.SiLU(),nn.Conv2d(24,24,1),nn.SiLU(),nn.Conv2d(24,2,1))
            return
        self.local=nn.Sequential(nn.Conv2d(8,20,3,padding=1),nn.SiLU(),nn.Conv2d(20,24,3,padding=1),nn.SiLU())
        self.axis=nn.Sequential(nn.Conv1d(48,32,5,padding=2),nn.SiLU(),
            nn.Conv1d(32,24,5,padding=6,dilation=3),nn.SiLU(),
            nn.Conv1d(24,12,5,padding=8,dilation=4),nn.SiLU())
        self.bound=nn.Sequential(nn.Conv2d(24,16,1),nn.SiLU(),nn.Conv2d(16,1,1))
        self.stand=nn.Sequential(nn.Conv2d(48,24,3,padding=2,dilation=2),nn.SiLU(),
            nn.Conv2d(24,16,3,padding=4,dilation=4),nn.SiLU(),nn.Conv2d(16,1,1))
    def forward(self,scan):
        xy=self.xy.expand(len(scan),-1,-1,-1)
        if self.radial:return self.distance(xy.norm(dim=1,keepdim=True)).flatten(2)
        h=self.local(torch.cat([scan,xy],1))
        def project(dim):
            return self.axis(torch.cat([h.mean(dim),h.amax(dim)],1)).unsqueeze(dim).expand(-1,-1,24,24)
        axes=torch.cat([project(2),project(3)],1)
        return torch.cat([self.bound(axes),self.stand(torch.cat([axes,h],1))],1).flatten(2)
