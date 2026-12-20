"""Train on extended training walks. All experts and the warning rule remain frozen."""
import sys, hashlib,json
from pathlib import Path
from unittest.mock import patch
import torch
from torch.nn import functional as F
import numpy as np
import t15_fit as f
from t15_fit import t,N
from models.listen_update import ListenUpdate,choose

OUT=f.OUT.parent/'transfer_16'
BASE=f.BASE.parent/'transfer_16'
def save(name,d):
    (OUT/name).write_text(json.dumps(d,indent=2,default=float,allow_nan=False))

@torch.no_grad()
def observations(part):
    root,base=(OUT,BASE) if part=='test' else (f.OUT,f.BASE)
    with patch.object(t,'OUT',root),patch.object(t,'BASE',base):
        z=t.extract(part)
    enc=t.ev.t.tr.Front().eval()
    raw=[];targets=[]
    for row in t.w.read(OUT/(part+'.json')):
        name=row['name']
        with np.load(BASE/(name+'_more.npz')) as a,np.load(BASE/(name+'_extra.npz')) as r,np.load(base/(name+'_trip.npz')) as prev:
            targets.append(a['paths'][:,-1]-prev['poses'][-1])
            rng=np.random.default_rng([row['seed'],160])
            x=r['clean']
            raw.append(np.abs(x+.02*r['empty'].mean(-1)[:,None,None]*rng.standard_normal(x.shape,dtype=np.float32)))
    x=torch.tensor(np.concatenate(raw))
    r,h,_=enc.radio_features(z['base'][:,-1],x,z['tx'][:,-1])
    return z,r,h,torch.tensor(np.concatenate(targets),dtype=torch.float32)

@torch.no_grad()
def warning(z):
    cfg=t.w.read(f.OUT/'settings.json')
    states=torch.load(f.OUT/'risk.pt',weights_only=True,map_location='cpu')
    inputs,_,_=f.features(z)
    pred=f.ensemble(states,inputs)
    risk=f.decide(pred,t.ts.load_decoder(),cfg['params'])[2]
    return risk>cfg['risk_quartiles'][2]

@torch.no_grad()
def features(z,r,h):
    dec=t.ts.load_decoder()
    (old,p),a=f.expert(z)
    new=dict(z)
    for k,obs in [('radio',r),('feat',h)]:
        new[k]=torch.cat([z[k][:,:2],obs[:,None]],1)
    (refresh,q),b=f.expert(new)
    # T14 consumes ordered observations and poses only. No time or target feature.
    channels=[((v.clamp_min(1.e-9).log()+6)/4).clamp(-3,2) for v in (p,q)]
    for v,params,rd in [(p,a,z['radio'][:,-1]),(q,b,r)]:
        channels.extend([dec.cover(v),v@dec.tail.T,params[1].sigmoid(),params[2].sigmoid(),
                         params[3].sigmoid(),rd.clamp(-4,4)])
    channels.extend([z['valid'][:,-1],z['valid'][:,-2:].mean(1)])
    x=torch.stack(channels,1)
    assert x.shape==(len(p),16,576) and torch.isfinite(x).all()
    return x,old,refresh

def loss(net,x,label):
    logits,clear,risk,hit=net(x)
    distance,valid=label.unbind(1)
    density=-(logits.log_softmax(1)*(-distance.square()/.65).softmax(1)).sum(1)
    def bce(a,b):return F.binary_cross_entropy_with_logits(a,b.float(),reduction='none')
    weight=.3+x[:,2]+x[:,8]
    aux=weight*(bce(clear,valid)+1.5*bce(risk,distance>6)+1.5*bce(hit,distance<2))
    return density+aux.mean(1)

def data(part):
    z,r,h,y=observations(part)
    x,old,refresh=features(z,r,h)
    label=torch.stack([(t.GRID-y[:,None]).norm(dim=-1),z['ok'].float()],1)
    return x,label,warning(z),old,refresh

def fit(train,val):
    x,y,w=[v.to(t.DEVICE) for v in train[:3]]
    a,b,c=[v.to(t.DEVICE) for v in val[:3]]
    states=[]
    for seed in (1601,1611,1621):
        rng=np.random.default_rng(seed)
        torch.manual_seed(seed)
        net=ListenUpdate().to(t.DEVICE)
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.025)
        best=np.inf
        for i in range(1,401):
            j=torch.randint(len(x),(48,),device=t.DEVICE)
            z=torch.cat([x[j],y[j]],1).unflatten(-1,(24,24))
            for dim in (-1,-2):
                if rng.random()<.5:z=z.flip(dim)
            if rng.random()<.5:z=z.transpose(-1,-2)
            z=z.flatten(2)
            obj=(loss(net,z[:,:16],z[:,16:])*(1+w[j].float())).mean()
            opt.zero_grad(set_to_none=True);obj.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            if i%40==0:
                with torch.no_grad():score=(loss(net,a,b)*(1+c.float())).mean().item()
                if score<best:
                    best=score;step=i
                    state={k:v.cpu().clone() for k,v in net.state_dict().items()}
        print(seed,step,best,flush=True)
        states.append(state)
    return states

@torch.no_grad()
def predict(states,x):
    out=[]
    for state in states:
        net=ListenUpdate()
        net.load_state_dict(state)
        out.append(torch.stack(net.eval()(x)))
    return torch.stack(out).mean(0)

def lock():
    files=[Path(__file__),Path(__file__).with_name('t16_eval.py'),Path(__file__).with_name('t16_data.py'),
           Path(__file__).parents[2]/'models/listen_update.py',f.OUT/'lock.json',
           *[OUT/k for k in ('PLAN.md','train.json','val.json','update.pt','decision.json')]]
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

def verify():
    assert t.hashes()==t.w.read(t.OUT/'lock.json') and f.hashes()==t.w.read(f.OUT/'lock.json')

def train():
    verify()
    assert not (OUT/'lock.json').exists()
    tr=data('train');v=data('val')
    x,label,w,old,refresh=v
    print('warnings',int(tr[2].sum()),int(w.sum()),flush=True)
    states=fit(tr,v)
    torch.save(states,OUT/'update.pt')
    pred=predict(states,x)
    dec=t.ts.load_decoder()
    def stats(idx):
        d=label[:,0].gather(1,idx)[w].numpy()
        return dict(first=(d[:,0]<2).mean(),any3=(d.min(1)<2).mean(),median=np.median(d[:,0]),
                    p90=np.percentile(d[:,0],90),over6=(d[:,0]>6).mean())
    def utility(a):
        return 5*a['first']+3*a['any3']-.4*a['median']-.4*a['p90']-2*a['over6']
    trials=[(cfg,stats(choose(pred,dec,cfg))) for cfg in [(g,r) for g in (.4,.8,1.3,2.) for r in (0.,.75,1.5,2.5)]]
    cfg,learned=max(trials,key=lambda v:utility(v[1]))
    direct=stats(refresh)
    result=dict(config=cfg,selected='learned' if utility(learned)>utility(direct) else 'refresh',
                validation=dict(held=stats(old),learned=learned,refresh=direct),flagged=int(w.sum()))
    print(result)
    save('decision.json',result)
    save('lock.json',lock())
if __name__=='__main__':
    torch.set_num_threads(3)
    train()
