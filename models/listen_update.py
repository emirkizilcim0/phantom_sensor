"""T16. Condition a spatial residual on the previous and fresh stopped listens."""
import torch
from torch import nn

class ListenUpdate(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Sequential(nn.Conv2d(16,24,1),nn.SiLU(),nn.Conv2d(24,16,1),nn.SiLU())
        self.motion=nn.Sequential(nn.Conv2d(16,12,3,padding=2,dilation=2),nn.SiLU(),
                                  nn.Conv2d(12,12,3,padding=3,dilation=3),nn.SiLU())
        self.out=nn.Sequential(nn.Conv2d(28,16,1),nn.SiLU(),nn.Conv2d(16,5,1))

    def forward(self,x):
        h=self.local(x.unflatten(-1,(24,24)))
        g,residual,clear,risk,hit=self.out(torch.cat([h,self.motion(h)],1)).flatten(2).unbind(1)
        logit=4*torch.lerp(x[:,0],x[:,1],g.sigmoid())+residual.tanh()
        return logit,clear,risk,hit

def choose(pred,decoder,config):
    logits,clear,risk,hit=pred
    floor,penalty=config
    p=logits.softmax(1)
    keep=torch.ones_like(p)
    chosen=[]
    for j in range(3):
        score=decoder.cover(p*keep).clamp_min(1e-8).log()+floor*nn.functional.logsigmoid(clear)
        if j==0:score+=.2*nn.functional.logsigmoid(hit)-penalty*risk.sigmoid()
        else:score.scatter_(1,torch.cat(chosen,1),-torch.inf)
        i=score.argmax(1,keepdim=True)
        keep=keep*(1-decoder.cover(torch.zeros_like(p).scatter_(1,i,1.)))
        chosen.append(i)
    return torch.cat(chosen,1)
