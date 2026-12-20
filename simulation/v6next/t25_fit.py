"""Transfer 25 training and blind inference helpers."""
from unittest.mock import patch
import json,sys
import numpy as np
import torch
from torch.nn import functional as F
import t24_eval as prev
from t24_eval import tf,s,t,registered
from models.bearing_fusion import BearingFusion
OUT=prev.OUT.parent/'transfer_25'
BASE=prev.BASE.parent/'transfer_25'
G=t.GRID
def save(name,x):
    (OUT/name).write_text(json.dumps(x,indent=2,default=float,allow_nan=False))

def encode(ref,scan):
    raw=ref['raw19'].half().float()
    q,p,_=prev.methods(ref['T19'],raw,scan)
    features=torch.cat([ref['x36'].half().float(),raw.transpose(0,1)/4,p],1)
    assert features.shape[1:]==(44,576) and torch.isfinite(features).all()
    return features,q['T24'],q['T19']

@torch.no_grad()
def dev(part):
    assert part in ('train','val')
    scan,w,items=prev.old(part)
    y,_,_,hard=prev.pack(items)
    ref={k:torch.cat([a[1][k] for a in items],int(k=='raw19')) for k in ('T19','raw19','x36')}
    x,ids,old=encode(ref,scan.repeat_interleave(8,0))
    return x,ids,old,y,w[:,1].repeat_interleave(8,0).bool(),hard

def labels(y):
    d=(G-y[:,None]).norm(dim=-1)
    a=G@y.T
    good=a.T>=G.norm(dim=1)*y.norm(dim=1,keepdim=True)*(.5**.5)
    return torch.stack([d,good.float(),(d<2).float(),(d>6).float()],1)

def loss(o,b,paired):
    logits,bearing,hit,miss,err=o
    d,ang,close,far=b.unbind(1)
    soft=(-d.square()/.60).softmax(1)
    ce=-(soft*logits.log_softmax(1)).sum(1).mean()
    def binary(x,y):return F.binary_cross_entropy_with_logits(x,y,reduction='none')
    penalty=2*binary(bearing,ang)+binary(hit,close)+1.5*binary(miss,far)+F.smooth_l1_loss(err,d/4,reduction='none')
    value=ce+penalty.mean()
    if paired:
        ix=d.argmin(1)
        h=torch.arange(len(d))
        j=h^1
        z=logits+.5*bearing
        margin=z[h,ix]-z[j,ix]+z[j,ix[j]]-z[h,ix[j]]
        value=value+.25*F.softplus(-margin).mean()
    return value

def train():
    assert not (OUT/'weights.pt').exists()
    x,_,_,y,_,hard=dev('train')
    v,_,_,vy,_,_=dev('val')
    w=labels(vy)
    b=labels(y)
    a=torch.arange(0,len(y),2)[hard[::2]]
    assert len(a) and torch.equal(hard[::2],hard[1::2])
    states=[];logs=[]
    for seed in (2501,2511,2521):
        torch.manual_seed(seed)
        net=BearingFusion()
        opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.03)
        best=np.inf
        for step in range(1,351):
            pair=a[torch.randint(len(a),(8,))]
            idx=torch.cat([torch.stack([pair,pair+1],1).flatten(),torch.randint(len(y),(16,))])
            z=torch.cat([x[idx],b[idx]],1).unflatten(-1,(24,24))
            for dim in (-1,-2):
                if torch.rand(())<.5:z=z.flip(dim)
            if torch.rand(())<.5:z=z.transpose(-1,-2)
            z=z.flatten(2)
            out=net(z[:,:44])
            cost=.5*loss(out[:,:16],z[:16,44:],True)+.5*loss(out[:,16:],z[16:,44:],False)
            opt.zero_grad(set_to_none=True);cost.backward();opt.step()
            if step%25==0:
                with torch.no_grad():val=loss(net(v),w,False).item()
                if val<best:
                    best=val;epoch=step
                    state={k:q.clone() for k,q in net.state_dict().items()}
        states.append(state);logs.append([seed,epoch,best]);print(logs[-1],flush=True)
    torch.save(states,OUT/'weights.pt');save('training.json',logs)

@torch.no_grad()
def infer(x):
    nets=[]
    for state in prev.load(OUT/'weights.pt'):
        net=BearingFusion()
        net.load_state_dict(state)
        nets.append(net.eval()(x))
    return torch.stack(nets).mean(0)
if __name__=='__main__':
    torch.set_num_threads(3);train()
