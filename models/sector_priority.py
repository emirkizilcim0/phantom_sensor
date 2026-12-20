"""Joint choice among two fixed sectors and three fixed search centers."""
from torch import nn
import torch

class SectorPriority(nn.Module):
    def __init__(self,sector_width,center_width):
        super().__init__()
        self.register_buffer('u',torch.zeros(sector_width))
        self.register_buffer('us',torch.ones(sector_width))
        self.register_buffer('v',torch.zeros(center_width))
        self.register_buffer('vs',torch.ones(center_width))
        def encoder(n):
            return nn.Sequential(nn.Linear(n,40),nn.SiLU(),nn.Dropout(.25),nn.Linear(40,16),nn.SiLU())
        self.sector=encoder(sector_width)
        self.center=encoder(center_width)
        def head(n):
            return nn.Sequential(nn.Linear(80,24),nn.SiLU(),nn.Dropout(.12),nn.Linear(24,n))
        self.sector_score=head(1)
        self.center_score=head(5)
        self.outside=nn.Linear(64,1)
    def forward(self,u,v,links):
        a=self.sector(((u-self.u)/self.us).clamp(-5,5))
        b=self.center(((v-self.v)/self.vs).clamp(-5,5))
        pooled=torch.cat([a.mean(1),b.mean(1),a.amax(1),b.amax(1)],1)
        ac=a+links@b/3
        bc=b+links.transpose(1,2)@a
        s=self.sector_score(torch.cat([ac,pooled[:,None].expand(-1,2,-1)],2)).squeeze(2)
        c=self.center_score(torch.cat([bc,pooled[:,None].expand(-1,3,-1)],2))
        return torch.cat([s,self.outside(pooled)],1),c
