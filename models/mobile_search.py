"""Transfer 12. Causal pose-aligned hidden-walker search with one stopped receiver."""
import torch
from torch import nn
from torch.nn import functional as F
from models.walk_search import XY

class MobileSearch(nn.Module):
    """All xy vectors are in consistent map axes, in metres. No scene file or reference."""
    def __init__(self):
        super().__init__()
        self.register_buffer('grid',torch.tensor(XY).reshape(1,24,24,2))
        self.register_buffer('mu',torch.zeros(12))
        self.register_buffer('sd',torch.ones(12))
        self.context=nn.Sequential(nn.Linear(12,8),nn.SiLU(),nn.Linear(8,4),nn.Tanh())
        self.local=nn.Sequential(nn.Conv2d(10,12,1),nn.SiLU(),nn.Conv2d(12,8,3,padding=1),nn.SiLU())
        self.motion=nn.Sequential(nn.Conv2d(8,8,3,padding=2,dilation=2),nn.SiLU(),
                                  nn.Conv2d(8,8,3,padding=4,dilation=4),nn.SiLU())
        self.update=nn.Conv2d(19,16,1)
        self.output=nn.Sequential(nn.Conv2d(16,8,1),nn.SiLU(),nn.Conv2d(8,1,1))
        self.displacement=nn.Sequential(nn.Linear(16,16),nn.SiLU(),nn.Linear(16,2))
    def align(self,state,shift):
        # A current-frame cell has coordinates grid + (current - previous) in the old frame.
        return F.grid_sample(state,(self.grid+shift[:,None,None,:])/6.9,align_corners=True)
    def forward(self,base,valid,radio,feat,tx,times):
        n,T=base.shape[:2]
        state=base.new_zeros(n,8,24,24)
        outputs=[];different=[]
        for i in range(T):
            b,r=base[:,i],radio[:,i]
            rx=self.grid.norm(dim=-1).expand(n,-1,-1)
            dist=(self.grid-tx[:,i,None,None]).norm(dim=-1)
            fields=torch.stack([(b+6).clamp(-6,6)/3.,valid[:,i],r.clamp(-5,5),
                                (b+r).softmax(-1)*100,rx.flatten(1)/5,dist.flatten(1)/5],1).reshape(n,6,24,24)
            c=self.context(((feat[:,i]-self.mu)/self.sd).clamp(-4,4))
            current=self.local(torch.cat((fields,c[:,:,None,None].expand(-1,-1,24,24)),1))
            prev=max(0,i-1)
            delta=tx[:,prev]-tx[:,i]
            dt=(times[:,i]-times[:,prev])/8
            history=self.align(state,delta)
            history=history+self.motion(history)
            travel=torch.cat([delta,dt[:,None]],1)[:,:,None,None].expand(-1,-1,24,24)
            gate,new=self.update(torch.cat([current,history,travel],1)).chunk(2,1)
            state=torch.lerp(history,new.tanh(),gate.sigmoid())
            pair=torch.cat([current,state],1)
            logits=b+r+self.output(pair).flatten(1)
            outputs.append(logits)
            pooled=(pair.flatten(2)*logits.softmax(-1)[:,None]).sum(-1)
            different.append(self.displacement(pooled))
        return torch.stack(outputs,1),torch.stack(different,1)
