"""Estimate error probabilities for three existing T19 picks with shared weights."""
import torch
from torch import nn

class Confidence(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.register_buffer('mu',torch.zeros(width))
        self.register_buffer('sd',torch.ones(width))
        self.local=nn.Sequential(nn.Linear(width,40),nn.SiLU(),nn.Dropout(.15),nn.Linear(40,24),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(72,32),nn.SiLU(),nn.Dropout(.1),nn.Linear(32,6))
    def forward(self,x):
        v=self.local(((x-self.mu)/self.sd).clamp(-5,5))
        context=torch.cat([v.mean(1),v.amax(1)],-1)
        return self.head(torch.cat([v,context[:,None].expand(-1,3,-1)],-1))

def reorder(ids,prob,policy):
    if policy is None:return ids.clone()
    weight,margin,cut=policy
    one,two,four,six,severe,err=prob.unbind(-1)
    score=two+.35*one-weight*(six+.6*severe+.25*err)
    top=score.argmax(1)
    gain=score.gather(1,top[:,None]).flatten()-score[:,0]
    switch=(gain>margin)&(six[:,0]>=cut)
    top=torch.where(switch,top,0)
    order=torch.arange(3).expand_as(ids).clone()
    order.scatter_(1,top[:,None],-1)
    return ids.gather(1,order.argsort(1))
