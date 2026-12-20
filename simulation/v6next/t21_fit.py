"""Confidence training with frozen candidate generation and validation-only ordering."""
import hashlib,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as F
import t20_fit as u
from t20_fit import m,t,s,load
from models.region_confidence import Confidence,reorder

OUT=u.OUT.parent/'transfer_21'
BASE=u.BASE.parent/'transfer_21'
def save(k,v):
    (OUT/k).write_text(json.dumps(v,indent=2,default=float,allow_nan=False))

def lock():
    assert u.lock()==t.w.read(u.OUT/'lock.json')
    root=Path(__file__).parents[2]
    files=[Path(__file__).with_name('t21_'+k+'.py') for k in ('fit','data','eval')]
    files+=[OUT/k for k in ('weights.pt','choice.json','val.json','PLAN.md')]
    files+=[root/'models/region_confidence.py',u.OUT/'lock.json',Path(__file__).with_name('t20_data.py')]
    return {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

def data(part):
    with patch.object(s,'OUT',OUT),patch.object(s,'BASE',BASE):
        return s.data(part)

@torch.no_grad()
def features(x):
    dec=t.ts.load_decoder()
    w=load(m.OUT/'weights.pt')
    f=m.enhance(w,x)
    raw=m.predict(w,'joint',f)
    ids,p=m.rank(raw,dec,t.w.read(m.OUT/'choice.json')['params'])
    w2=load(u.OUT/'weights.pt')
    alt=m.predict(w2,'joint',u.enhance(w2,x))
    def gather(z):
        return z.transpose(1,2).gather(1,ids[:,:,None].expand(-1,-1,z.shape[1]))
    feats=[gather(f)]
    for a in (raw,alt):
        prob=a[0].softmax(1)
        expert=torch.stack([*a[1:],dec.cover(prob),prob@dec.tail.T,prob.clamp_min(1.e-9).log()],1)
        feats.append(gather(expert))
    # Keep the order context. Input distances describe only proposed centers.
    points=t.GRID[ids]
    feats.extend([torch.cdist(points,points)/6,torch.eye(3).expand(len(ids),-1,-1)])
    h=torch.cat(feats,-1)
    assert torch.isfinite(h).all()
    return ids,h

def error(ids,y):return (t.GRID[ids]-y[:,None]).norm(dim=-1)

def labels(d):
    return torch.stack([d<1,d<2,d>4,d>6,d>7.5,d/6],-1).float()

def objective(logits,y):
    cls=F.binary_cross_entropy_with_logits(logits[...,:5],y[...,:5],reduction='none')
    return (cls*cls.new_tensor([.5,1.5,.5,1.5,1])).mean()+.45*(logits[...,5]-y[...,5]).square().mean()

def fit(x,d,v,e):
    targets=labels(d);val=labels(e)
    models=[]
    torch.set_num_threads(2)
    for seed in (2101,2111,2121,2131,2141):
        torch.manual_seed(seed)
        net=Confidence(x.size(-1))
        net.mu.copy_(x.mean((0,1)))
        net.sd.copy_(x.std((0,1)).clamp_min(.0001))
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.035)
        best=float('inf')
        for step in range(1,501):
            net.train()
            i=torch.randint(len(x),(96,))
            loss=objective(net(x[i]),targets[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step%25==0:
                with torch.no_grad():score=float(objective(net.eval()(v),val))
                if score<best:
                    best=score;epoch=step
                    state={k:a.detach().clone() for k,a in net.state_dict().items()}
        print('confidence',seed,epoch,best,flush=True)
        models.append(state)
    return models

@torch.no_grad()
def probabilities(states,x):
    preds=[]
    for st in states:
        net=Confidence(x.size(-1))
        net.load_state_dict(st)
        r=net.eval()(x)
        preds.append(torch.cat([r[...,:5].sigmoid(),r[...,5:]],-1))
    return torch.stack(preds).mean(0)

def choose(ids,p,z):
    base=t.measure(ids,z)[0]
    eligible=[]
    for w in (.25,.5,1.,2.):
        for margin in (0.,.05,.1,.2,.35):
            for cut in (0.,.3,.45,.6):
                cfg=(w,margin,cut)
                picks=reorder(ids,p,cfg)
                changes=int((picks[:,0]!=ids[:,0]).sum())
                if not changes:continue
                r=t.measure(picks,z)[0]
                if (r['first']>=base['first'] and r['within1']>=base['within1'] and
                    r['median']<=base['median'] and r['over6']<base['over6'] and r['p90']<=base['p90']):
                    cost=r['p90']+6*r['over6']+.3*r['median']-4*r['first']-2*r['within1']
                    eligible.append((cost,changes,cfg))
    cfg=min(eligible)[2] if eligible else None
    pick=reorder(ids,p,cfg)
    result=dict(policy=cfg,eligible=len(eligible),base=base,selected=t.measure(pick,z)[0],changes=int((pick[:,0]!=ids[:,0]).sum()))
    print(result,flush=True)
    save('choice.json',result)

def train():
    assert not (OUT/'lock.json').exists()
    assert u.lock()==t.w.read(u.OUT/'lock.json')
    x,y,_=m.train_inputs()
    ids,h=features(x)
    z=data('val')
    region,v=features(m.pack(z)[0])
    states=fit(h,error(ids,y),v,error(region,z['target'][:,-1]))
    torch.save(states,OUT/'weights.pt')
    p=probabilities(states,v)
    choose(region,p,z)
    np.savez_compressed(OUT/'val_predictions.npz',ids=region.numpy(),confidence=p.numpy(),target=z['target'][:,-1].numpy())

if __name__=='__main__':
    torch.set_num_threads(3)
    train()
