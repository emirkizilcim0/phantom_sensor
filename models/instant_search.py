"""T17: correct spatial experts and sequentially rank distinct search regions."""
import torch
from torch import nn
from torch.nn import functional as F

class InstantSearch(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(30,28,1),nn.SiLU(),nn.Conv2d(28,16,1),nn.SiLU())
        self.local=nn.Sequential(nn.Conv2d(16,16,3,padding=1),nn.SiLU(),
                                 nn.Conv2d(16,12,3,dilation=2,padding=2),nn.SiLU())
        self.head=nn.Sequential(nn.Conv2d(28,24,1),nn.SiLU(),nn.Conv2d(24,8,1))

    def forward(self,x):
        h=self.stem(x.unflatten(-1,(24,24)))
        z=self.head(torch.cat([h,self.local(h)],1)).flatten(2)
        # Spatial experts: T12, T14 and the scan-only prior.
        prior=(z[:,:3].softmax(1)*x[:,[8,11,17]]).sum(1)*4
        return prior+z[:,3].tanh()*1.5,*z[:,4:].unbind(1)

def ranked(pred,decoder,params):
    """The frozen coverage layer learned in T9 scores remaining mass for each center."""
    density,clear,risk,hit,err=pred
    penalty,geometry=params
    p=density.softmax(1)
    bias=geometry*F.logsigmoid(clear)
    keep=torch.ones_like(p)
    picks=[]
    for j in range(3):
        coverage=decoder.cover(p*keep).clamp_min(1e-8)
        score=coverage.log()+bias
        if not j:
            score+=.25*F.logsigmoid(hit)-penalty*(risk.sigmoid()+.25*err)
        else:
            score.scatter_(1,torch.cat(picks,1),-torch.inf)
        pick=score.argmax(1,keepdim=True)
        picks.append(pick)
        keep=keep*(1-decoder.cover(torch.zeros_like(p).scatter_(1,pick,1.)))
    return torch.cat(picks,1),p
