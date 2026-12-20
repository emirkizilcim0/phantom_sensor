"""Learned fusion of two frozen spatial experts, conditional on a hidden walker."""
import torch
from torch import nn
from torch.nn import functional as F
from models.walk_search import XY

def inputs(p12,p14,fields,valid,tx,decoder):
    """All maps are robot observations or expert outputs, in the final stop frame."""
    grid=p12.new_tensor(XY).view(1,1,24,24,2)
    coords=grid+(tx-tx[:,-1:])[:,:,None,None,:]
    aligned=F.grid_sample(valid.reshape(-1,1,24,24),coords.reshape(-1,24,24,2)/6.9,
                          align_corners=True).reshape(-1,3,576)
    _,clear,hit,tail,dist=fields
    channels=[*aligned.unbind(1),clear.sigmoid(),hit.sigmoid(),tail.sigmoid(),dist/2,
              grid.norm(dim=-1).reshape(1,-1).expand_as(p12)/6]
    for p in (p12,p14):
        channels.extend([((p.clamp_min(1e-8).log()+6)/4).clamp(-3,2),
                         decoder.cover(p),p@decoder.tail.T])
    return torch.stack(channels,1)

class RiskFusion(nn.Module):
    """Cell gate, endpoint residual, standability and conditional error heads."""
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv1d(14,24,1),nn.SiLU(),nn.Conv1d(24,16,1),nn.SiLU())
        self.context=nn.Sequential(nn.Conv2d(16,12,3,padding=1),nn.SiLU(),
                                   nn.Conv2d(12,8,3,dilation=2,padding=2),nn.SiLU())
        self.output=nn.Sequential(nn.Conv1d(38,24,1),nn.SiLU(),nn.Conv1d(24,6,1))

    def forward(self,x):
        h=self.stem(x)
        c=self.context(h.unflatten(-1,(24,24))).flatten(2)
        gate,residual,stand,risk,hit,error=self.output(torch.cat([x,h,c],1)).unbind(1)
        logits=torch.lerp(x[:,8],x[:,11],gate.sigmoid())*4+residual.tanh()
        return logits,stand,risk,hit,error,gate

def decide(outputs,decoder,settings):
    logits,stand,risk,hit,error,_=outputs
    floor,penalty=settings
    p=logits.softmax(-1)
    bias=floor*F.logsigmoid(stand)
    keep=torch.ones_like(p)
    picks=[]
    for j in range(3):
        score=decoder.cover(p*keep).clamp_min(1e-8).log()+bias
        if j==0:
            score+=.25*F.logsigmoid(hit)-penalty*(risk.sigmoid()+.35*error)
        else:
            score.scatter_(1,torch.cat(picks,1),-torch.inf)
        i=score.argmax(1,keepdim=True)
        keep=keep*(1-decoder.cover(torch.zeros_like(p).scatter_(1,i,1.)))
        picks.append(i)
    idx=torch.cat(picks,1)
    return idx,p,risk.sigmoid().gather(1,idx[:,:1]).flatten()
