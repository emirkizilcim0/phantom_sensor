"""Transfer 19. Independent angular and range encoders, then learned endpoint fusion."""
import torch
from torch import nn
from torch.nn import functional as F
from models.walk_search import XY

def bins(grid,angular):
    # Coordinate labels in SLAM axes. Build a fixed pooling index once.
    if angular:
        return ((torch.atan2(grid[...,1],grid[...,0])/(2*torch.pi)*16+.5).floor().long()%16)
    return (grid.norm(dim=-1)/.8).long().clamp_max(7)

class AxisNet(nn.Module):
    def __init__(self,angular):
        super().__init__()
        count=16 if angular else 8
        self.register_buffer('pool',F.one_hot(bins(torch.tensor(XY),angular),count).float())
        self.cell=nn.Sequential(nn.Conv1d(30,24,1),nn.SiLU(),nn.Conv1d(24,12,1),nn.SiLU())
        mode='circular' if angular else 'zeros'
        self.head=nn.Sequential(nn.Conv1d(26,24,3,padding=1,padding_mode=mode),nn.SiLU(),
            nn.Conv1d(24,16,3,padding=2,dilation=2,padding_mode=mode),nn.SiLU(),nn.Conv1d(16,3,1))

    def forward(self,x):
        h=self.cell(x)
        prior=(x[:,11]*4).softmax(-1)
        mass=(prior@self.pool).clamp_min(1e-7)
        avg=(h@self.pool)/self.pool.sum(0)
        local=((h*prior[:,None])@self.pool)/mass[:,None]
        context=torch.stack([mass.log()/4,mass],1)
        delta,close,far=self.head(torch.cat([avg,local,context],1)).unbind(1)
        return mass.log()+delta,close,far

class JointSearch(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(36,24,1),nn.SiLU(),nn.Conv2d(24,16,1),nn.SiLU())
        self.spatial=nn.Sequential(nn.Conv2d(16,12,3,padding=1),nn.SiLU(),
                                   nn.Conv2d(12,12,3,padding=3,dilation=3),nn.SiLU())
        self.output=nn.Sequential(nn.Conv2d(28,24,1),nn.SiLU(),nn.Conv2d(24,6,1))

    def forward(self,x):
        h=self.stem(x.unflatten(-1,(24,24)))
        residual,clear,hit,tail,opposite,err=self.output(torch.cat([h,self.spatial(h)],1)).flatten(2).unbind(1)
        return x[:,11]*4+2*residual.tanh(),clear,hit,tail,opposite,err

def rank(raw,decoder,cfg):
    logits,clear,hit,tail,opposite,err=raw
    clearance,risk,direction=cfg
    p=logits.softmax(1)
    keep=torch.ones_like(p)
    picks=[]
    for j in range(3):
        score=decoder.cover(p*keep).clamp_min(1.e-8).log()+clearance*F.logsigmoid(clear)
        if j==0:
            score+=.3*F.logsigmoid(hit)-risk*(tail.sigmoid()+.25*err)-direction*opposite.sigmoid()
        else:score.scatter_(1,torch.cat(picks,1),-torch.inf)
        pick=score.argmax(1,keepdim=True)
        keep=keep*(1-decoder.cover(torch.zeros_like(p).scatter_(1,pick,1.)))
        picks.append(pick)
    return torch.cat(picks,1),p
