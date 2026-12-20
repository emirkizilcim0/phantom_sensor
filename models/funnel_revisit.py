"""T31. Small binary heads and a shared, circular polar correction network."""
import torch
from torch import nn
from torch.nn import functional as F

class Decision(nn.Module):
    def __init__(self,mean,std,nout=1,width=12):
        super().__init__()
        self.register_buffer('mean',mean)
        self.register_buffer('std',std)
        self.head=nn.Sequential(nn.Linear(len(mean),width),nn.SiLU(),nn.Dropout(.25),nn.Linear(width,nout))
    def forward(self,x):
        return self.head(((x-self.mean)/self.std).clamp(-4,4))

class Revisit(nn.Module):
    """Original evidence and latest available evidence use the same spatial encoder."""
    def __init__(self,channels):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(channels,20,1),nn.SiLU(),nn.Conv2d(20,12,1),nn.SiLU())
        self.combine=nn.Sequential(nn.Conv2d(12*3+3,16,1),nn.SiLU())
        self.local=nn.Conv2d(16,12,3,padding=(1,0))
        self.context=nn.Conv2d(16,12,3,dilation=(3,4),padding=(3,0))
        self.out=nn.Sequential(nn.Conv2d(40,16,1),nn.SiLU(),nn.Conv2d(16,1,1))
    def forward(self,before,latest,info):
        a=self.encoder(before);b=self.encoder(latest)
        h=self.combine(torch.cat([a,b,b-a,info],1))
        local=F.silu(self.local(F.pad(h,(1,1,0,0),mode='circular')))
        context=F.silu(self.context(F.pad(h,(4,4,0,0),mode='circular')))
        change=self.out(torch.cat([h,local,context],1))[:,0]
        # Base polar log mass and freshest T19 polar mass. Avoid training on the held-out target.
        recent=4*latest[:,36]+latest[:,-1].clamp_min(.001).log()
        recent=recent.flatten(1).log_softmax(1).view_as(recent)
        return .55*(4*info[:,0]-7)+.45*recent+change
