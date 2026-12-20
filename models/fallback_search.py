"""Transfer 18. Conditional search after one or two unsuccessful region checks."""
import torch
from torch import nn
from torch.nn import functional as F

class Fallback(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Sequential(nn.Conv2d(36,24,1),nn.SiLU(),nn.Conv2d(24,16,1),nn.SiLU())
        self.context=nn.Sequential(nn.Conv2d(16,12,3,padding=1),nn.SiLU(),
                                   nn.Conv2d(12,12,3,dilation=3,padding=3),nn.SiLU())
        self.head=nn.Sequential(nn.Conv2d(28,20,1),nn.SiLU(),nn.Conv2d(20,3,1))

    def forward(self,x):
        h=self.local(x.unflatten(-1,(24,24)))
        return self.head(torch.cat([h,self.context(h)],1)).flatten(2)

def condition(fields,heat,previous,decoder):
    """Estimate remaining mass and overlap with the frozen learned coverage filter."""
    keep=torch.ones_like(heat)
    for pick in previous.split(1,1):
        keep=keep*(1-decoder.cover(torch.zeros_like(heat).scatter_(1,pick,1.)))
    overlap=decoder.cover(1-keep)/decoder.kernel.sum()
    remaining=decoder.cover(heat*keep)
    features=torch.stack([keep,overlap,remaining*4,
                          remaining.clamp_min(1.e-8).log()/4,
                          decoder.cover(heat)*4,keep*heat*100],1)
    return torch.cat([fields,features],1)

def rank(x,outputs,previous,params):
    mix,geom,redundancy=params
    hit,stand,_=outputs.unbind(1)
    score=torch.lerp(x[:,33]*4,F.logsigmoid(hit),mix)
    score+=geom*F.logsigmoid(stand)-redundancy*x[:,31]
    return score.scatter(1,previous,-torch.inf).argmax(1,keepdim=True)
