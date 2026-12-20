"""Transfer 14. Three ordered T12 encoder observations to endpoint and error distributions."""
import torch
from torch import nn
from torch.nn import functional as F
from models.walk_search import XY

class FocusSearch(nn.Module):
    def __init__(self,radio=True):
        super().__init__()
        self.radio=radio
        self.register_buffer('grid',torch.tensor(XY).reshape(1,24,24,2))
        self.register_buffer('mu',torch.zeros(12))
        self.register_buffer('sd',torch.ones(12))
        self.context=nn.Sequential(nn.Linear(12,8),nn.SiLU(),nn.Linear(8,3),nn.Tanh())
        self.cells=nn.Sequential(nn.Conv2d(10,12,1),nn.SiLU(),nn.Conv2d(12,8,3,padding=1),nn.SiLU())
        self.spatial=nn.Sequential(nn.Conv2d(24,20,1),nn.SiLU(),
            nn.Conv2d(20,16,3,padding=2,dilation=2),nn.SiLU(),
            nn.Conv2d(16,12,3,padding=4,dilation=4),nn.SiLU())
        self.head=nn.Sequential(nn.Conv2d(36,24,1),nn.SiLU(),nn.Conv2d(24,5,1))

    def forward(self,base,valid,radio,feat,tx):
        n=base.shape[0]
        # Static geometry evaluated in the final receiver frame. Radio features
        # retain time order so the network can learn how older evidence decays.
        shift=tx-tx[:,-1:]
        coords=self.grid[:,None]+shift[:,:,None,None]
        rx=coords.norm(dim=-1).flatten(2)
        dt=(coords-tx[:,:,None,None]).norm(dim=-1).flatten(2)
        context=self.context(((feat-self.mu)/self.sd).clamp(-4,4))
        if not self.radio:
            radio=torch.zeros_like(radio)
            context=torch.zeros_like(context)
        fields=torch.stack([((base+6)/3).clamp(-2,2),valid,radio.clamp(-4,4),
                            100*(base+radio).softmax(-1),torch.ones_like(base)],2)
        aligned=F.grid_sample(fields.reshape(-1,5,24,24),coords.reshape(-1,24,24,2)/6.9,align_corners=True)
        other=torch.cat([rx[:,:,None]/5,dt[:,:,None]/5,context[:,:,:,None].expand(-1,-1,-1,576)],2)
        h=self.cells(torch.cat([aligned,other.reshape(-1,5,24,24)],1)).reshape(n,24,24,24)
        z=self.head(torch.cat([h,self.spatial(h)],1)).flatten(2)
        return z.unbind(1)  # density, clearance, within 2m, over 6m, distance
