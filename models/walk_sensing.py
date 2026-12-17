"""Causal amplitude features and lightweight learned heads for stopped Pygame listens."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from models.walk_search import XY, SearchHeatmap, regions, scan_map
from models.funnel import dynamic_funnel

HOME=Path(__file__).resolve().parents[1]/'slam_out/v6_next/transfer_06'

def describe(a):
    """Batch of real 4 s windows. No calibration trace or parameters of the emitter."""
    a=np.asarray(a,np.float32)
    if a.shape[1:]!=(400,52) or not np.isfinite(a).all() or (a<0).any():
        raise ValueError('Expected finite nonnegative 400 x 52 packet magnitudes')
    z=a/np.maximum(a.mean((1,2),keepdims=True),1.e-12)
    z=z-z.mean(1,keepdims=True)
    dz=np.diff(z,axis=1)
    # Multi-scale variability, temporal and subcarrier correlations. No position or identity input.
    def energy(x):return np.sqrt(np.mean(x*x,(1,2))+1.e-12)
    noise=energy(dz)
    feat=[noise,energy(z),energy(z.mean(2,keepdims=True)),energy(np.diff(z,axis=2))]
    for size in (5,25,100):
        b=z.reshape(len(z),-1,size,52).mean(2)
        feat.extend([energy(b),energy(b.mean(2,keepdims=True)),energy(b)/(noise+1.e-6)])
    for gap in (1,5,20,50):
        feat.append(np.mean(z[:,gap:]*z[:,:-gap],axis=(1,2))/(np.mean(z*z,axis=(1,2))+1e-8))
    for v in (z,dz):
        q=np.square(v).mean(2)
        feat.extend([np.sqrt(q.max(1)),q.max(1)/(q.mean(1)+1e-8)])
    feat.extend([z.std(1).max(1),z.std(1).std(1)])
    raw=np.stack(feat,1)
    return np.arcsinh(raw*50.).astype('f')

def context(features):
    """Current window plus extrema over the preceding windows from the same stop."""
    return np.concatenate([features,np.maximum.accumulate(features,axis=-2),
                           np.minimum.accumulate(features,axis=-2)],-1)

def spectrum(a):
    """Frequency-agnostic summaries for the learned interference veto. No device flag."""
    z=np.asarray(a,np.float32)
    z=z/np.maximum(z.mean((1,2),keepdims=True),1.e-12)
    z=z-z.mean(1,keepdims=True)
    power=np.abs(np.fft.rfft(z,axis=1)[:,1:])**2
    p=np.sort(power.mean(-1),axis=-1)
    blocks=np.sort(power.mean(-1).reshape(len(z),40,5).sum(-1),axis=-1)
    # Include common-mode alignment across subcarriers. Keep all frequencies.
    coh=np.mean(z,axis=-1).std(1)/np.maximum(z.std((1,2)),1.e-6)
    return np.concatenate([np.log(p[:,::10]+1e-8),np.log(p[:,-8:]+1e-8),
                           np.log(blocks[:,-6:]+1e-8),coh[:,None]],1).astype('f')

def fusion_features(x,base):
    # CSI, two recurrent networks, final presence vote, peak visibility, scan detector.
    return np.concatenate([x,base[...,[1,2,3,4,10,13]]],-1).astype('f')

def ranking_features(x,p,tx,scores):
    """Each region sees the same listen plus the region and transmitter coordinates in metres."""
    tx=np.broadcast_to(tx[...,None,:],p.shape)
    z=np.broadcast_to(x[...,None,:],p.shape[:-1]+x.shape[-1:])
    return np.concatenate([z,p,tx,p-tx,np.linalg.norm(p,axis=-1,keepdims=True),
                           np.linalg.norm(p-tx,axis=-1,keepdims=True),scores[...,None]],-1).astype('f')

class Heads(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.register_buffer('mu',torch.zeros(width))
        self.register_buffer('sd',torch.ones(width))
        self.net=nn.Sequential(nn.Linear(width,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU(),nn.Linear(12,1))
    def forward(self,x):
        return self.net(((x-self.mu)/self.sd).clamp(-5,5)).squeeze(-1)

def load_heads(states):
    models=[]
    for state in states:
        n=Heads(len(state['mu']))
        n.load_state_dict(state)
        models.append(n.eval())
    return models

@torch.no_grad()
def score(models,x):
    a=torch.as_tensor(x,dtype=torch.float32)
    return torch.stack([n(a).sigmoid() for n in models]).mean(0).numpy()

def load_search(path=HOME/'search.pt'):
    net=SearchHeatmap()
    net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    return net.eval()

@torch.no_grad()
def spatial(net,images):
    out=net(torch.tensor(images,dtype=torch.float32))
    heat=out[:,0].softmax(1).numpy()
    raw=out[:,1:].sigmoid().numpy()
    return heat,raw

def proposals(raw,alpha):
    z=raw[:,0]*(1-alpha)+raw[:,1]*alpha
    idx=regions(z)
    return XY[idx],np.take_along_axis(z,idx,1)

def alternatives(candidates,tracked):
    """Keep a track as the first estimate. Remove the most redundant search alternative."""
    distance=np.linalg.norm(candidates-tracked[...,None,:],axis=-1)
    omit=np.where(distance.min(-1)<2.,distance.argmin(-1),2)
    keep=np.arange(3)!=omit[...,None]
    others=candidates[keep].reshape(*tracked.shape[:-1],2,2)
    return np.concatenate([tracked[...,None,:],others],axis=-2)

def sector(heat,first):
    """Rendering only. Centre the existing adaptive funnel on the first learned search region."""
    f=dynamic_funnel(XY,heat,np.ones(len(XY),bool),np.zeros(2),float(np.arctan2(first[1],first[0])))
    if f is not None:
        radius=float(np.linalg.norm(first))
        f.update(near=min(f['near'],radius),far=max(f['far'],radius),state='fresh',age=0.)
    return f
