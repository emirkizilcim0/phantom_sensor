"""Ordered per-stop spatial evidence and risk for fixed three-center searches."""
import torch
from torch import nn

class BearingFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.history=nn.Sequential(nn.Conv1d(3,12,1),nn.SiLU(),nn.Conv1d(12,8,1))
        self.stem=nn.Sequential(nn.Conv1d(52,28,1),nn.SiLU(),nn.Conv1d(28,16,1),nn.SiLU())
        self.context=nn.Sequential(nn.Conv2d(16,12,3,padding=2,dilation=2),nn.SiLU(),
                                   nn.Conv2d(12,12,3,padding=4,dilation=4),nn.SiLU())
        self.head=nn.Sequential(nn.Conv1d(28,20,1),nn.SiLU(),nn.Conv1d(20,5,1))

    def forward(self,x):
        h=self.stem(torch.cat([x,self.history(x[:,14:17])],1))
        c=self.context(h.unflatten(-1,(24,24))).flatten(2)
        shift,bearing,hit,miss,err=self.head(torch.cat([h,c],1)).unbind(1)
        return torch.stack((x[:,36]*4+3*shift.tanh(),bearing,hit,miss,err))
