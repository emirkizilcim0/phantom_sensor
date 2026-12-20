"""Causal stopped-receiver search. No simulator, map file or truth dependencies."""
from pathlib import Path
from collections import deque
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from models import walk_sensing as ws

HOME=Path(__file__).resolve().parents[1]/'slam_out/v6_next/transfer_11'

class Decoder(nn.Module):
    """Frozen T10 three-region decoder, shared by both experimental modes."""
    def __init__(self,kernel,tail,clearance,penalty):
        super().__init__()
        self.register_buffer('kernel',kernel)
        self.register_buffer('tail',tail)
        self.clearance=clearance
        self.penalty=penalty

    def cover(self,x):
        return F.conv2d(x.reshape(-1,1,24,24),self.kernel,padding=4).flatten(1)

    def forward(self,logits,valid):
        p=logits.softmax(1)
        bias=self.clearance*valid.clamp_min(.001).log()
        keep=torch.ones_like(p)
        selected=torch.zeros_like(p)
        out=[]
        for slot in range(3):
            scores=self.cover(p*keep).clamp_min(1e-9).log()+bias
            if slot==0:scores=scores-self.penalty*(p@self.tail.T)
            pick=scores.masked_fill(selected.bool(),-torch.inf).argmax(1,keepdim=True)
            out.append(pick)
            selected.scatter_(1,pick,1.)
            keep=keep*(1-self.cover(torch.zeros_like(p).scatter_(1,pick,1.)))
        return torch.cat(out,1),p

class Temporal(nn.Module):
    """Shared state for motion presence and a residual to the spatial distribution."""
    def __init__(self,width):
        super().__init__()
        self.register_buffer('mu',torch.zeros(width))
        self.register_buffer('sd',torch.ones(width))
        self.register_buffer('grid',torch.tensor(ws.XY.copy()))
        self.rnn=nn.GRU(width,24,batch_first=True)
        self.presence=nn.Sequential(nn.Linear(24,12),nn.SiLU(),nn.Linear(12,1))
        self.context=nn.Linear(24,6)
        self.cell=nn.Sequential(nn.Linear(12,16),nn.SiLU(),nn.Linear(16,1))

    def forward(self,features,radio,tx):
        # Each index ends two seconds later than the previous one. No future inputs.
        h,_=self.rnn(((features-self.mu)/self.sd).clamp(-5,5))
        n,t,k=radio.shape
        prev=F.pad(radio[:,:-1],(0,0,1,0))
        older=F.pad(prev[:,:-1],(0,0,1,0))
        geom=torch.stack([(self.grid-tx[:,None]).norm(dim=-1)/4.,
                          self.grid.norm(dim=-1).expand(n,-1)/4.],-1)
        e=torch.cat([self.context(h).tanh()[:,:,None].expand(-1,-1,k,-1),
                     geom[:,None].expand(-1,t,-1,-1),
                     torch.stack([radio,prev,older,radio-prev],-1).clamp(-6,6)],-1)
        correction=self.cell(e).squeeze(-1)
        return self.presence(h).squeeze(-1),radio+correction

def load_models(folder=HOME):
    bundle=torch.load(folder/'temporal.pt',weights_only=True,map_location='cpu')
    nets=[]
    for state in bundle['models']:
        model=Temporal(len(state['mu']))
        model.load_state_dict(state)
        nets.append(model.eval())
    return nets,bundle['thresholds']

def load_decoder(folder=HOME):
    return Decoder(**torch.load(folder/'decode.pt',weights_only=True,map_location='cpu')).eval()

def temporal(nets,features,radio,tx):
    out=[net(features,radio,tx) for net in nets]
    return tuple(torch.stack(v).mean(0) for v in zip(*out))

class StoppedSearch:
    """One rolling window per 50 new packets. Reset on any stream boundary."""
    def __init__(self,mode,folder=HOME):
        if mode not in ('t10','temporal'):raise ValueError(mode)
        self.mode=mode
        self.encoder=torch.jit.load(str(folder/'encoder.pt'),map_location='cpu').eval()
        self.decoder=load_decoder(folder)
        if mode=='temporal':self.nets,self.thresholds=load_models(folder)
        self.frames=deque(maxlen=9)

    def reset(self):
        self.frames.clear()

    @torch.inference_mode()
    def observe(self,scan,x,tx):
        if x.shape!=(400,52) or not np.isfinite(x).all() or (x<0).any():
            self.reset()
            raise ValueError('Expected a 4 s amplitude window')
        tx=torch.as_tensor(tx,dtype=torch.float32).reshape(1,2)
        base,valid,delta,feat,trust=self.encoder(torch.as_tensor(scan,dtype=torch.float32),
                                              torch.as_tensor(x[None],dtype=torch.float32),tx)
        desc=torch.from_numpy(ws.describe(x[None]))
        self.frames.append((torch.cat([feat,desc],1),delta))
        result=dict(trust=float(trust.item()),windows=1)
        if self.mode=='temporal':
            frames=list(self.frames)[::-4][::-1]
            features,radio=[torch.stack(v,1) for v in zip(*frames)]
            presence,adjustment=temporal(self.nets,features,radio,tx)
            delta=adjustment[:,-1]
            result.update(windows=len(frames),activity=float(presence[0,-1].sigmoid()),
                          threshold=self.thresholds[len(frames)-1])
        ix,heat=self.decoder(base+delta,valid)
        return dict(result,centres=ws.XY[ix[0].numpy()],heat=heat[0].numpy())
