"""Development training for T19. No test inputs."""
import hashlib,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F
import t18_fit as h
from t18_fit import s,t,N
from models.directional_search import AxisNet,JointSearch,bins,rank

OUT=h.OUT.parent/'transfer_19'
BASE=h.BASE.parent/'transfer_19'
SEEDS=(1901,1911,1921)

def save(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,default=float,allow_nan=False))

def verify():
    h.verify()
    assert h.lock()==t.w.read(h.OUT/'lock.json')

def hashes():
    here=Path(__file__)
    paths=[here,here.with_name('t19_data.py'),here.with_name('t19_eval.py'),here.parents[2]/'models/directional_search.py',
           h.OUT/'lock.json',*[OUT/p for p in ('PLAN.md','val.json','weights.pt','choice.json')]]
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

def data(part):
    with patch.object(s,'OUT',OUT),patch.object(s,'BASE',BASE):
        return s.data(part)

def train_inputs():
    packs=[]
    for i,k in [(12,'train'),(14,'train'),(15,'train'),(14,'val'),(15,'val'),(17,'val'),(18,'val')]:
        root=OUT.parent/f'transfer_{i}'
        base=BASE.parent/f'transfer_{i}'
        with patch.object(s,'OUT',root),patch.object(s,'BASE',base):
            # T17 loader defaults to T15 for train. Resolve the requested split explicitly.
            if k=='train':
                with patch.object(s.f,'OUT',root),patch.object(s.f,'BASE',base):
                    z=s.data(k)
            else:z=s.data(k)
        packs.append(pack(z))
        print('development',i,k,len(packs[-1][0]),flush=True)
    return tuple(torch.cat(a) for a in zip(*packs))

def pack(z):
    return s.inputs(s.blind(z))[0],z['target'][:,-1],z['ok'].float()

def angle(y):
    return torch.atan2(y[...,1],y[...,0])

def gap(a,b):
    delta=(a-b).abs()%(2*torch.pi)
    return torch.minimum(delta,2*torch.pi-delta)

def pairs(y):
    i,j=torch.triu_indices(N,N,1,device=y.device)
    offsets=torch.arange(0,len(y),N,device=y.device)[:,None]
    a,b=(offsets+i).flatten(),(offsets+j).flatten()
    r=y.norm(dim=-1)
    theta=angle(y)
    keep=((r[a]-r[b]).abs()<=.5)&(gap(theta[a],theta[b])>=torch.pi/2)
    return a[keep],b[keep]

def margin(logits,y,ab):
    a,b=ab
    ids=bins(y,True)
    return logits[a,ids[a]]+logits[b,ids[b]]-logits[b,ids[a]]-logits[a,ids[b]]

def objective(net,kind,x,y,ok,ab=None):
    out=net(x)
    if kind=='joint':
        logits,valid,hit,tail,opp,err=out
        grid=t.GRID.to(x.device)
        d=(grid-y[:,None]).norm(dim=-1)
        large=gap(angle(grid),angle(y)[:,None])>torch.pi/2
        ce=-((-d.square()/.62).softmax(1)*logits.log_softmax(1)).sum(1)
        def bce(z,v):return F.binary_cross_entropy_with_logits(z,v.float(),reduction='none')
        aux=(bce(valid,ok)+1.5*bce(hit,d<2)+2*bce(tail,d>6)+1.5*bce(opp,large)
             +F.smooth_l1_loss(err,d/4,reduction='none'))
        return ce.mean()+((.25+x[:,9]+x[:,12])*aux).mean()
    logits,close,far=out
    angular=kind!='range'
    centers=torch.arange(logits.shape[1],device=x.device)
    if angular:
        d=gap(centers*torch.pi/8,angle(y)[:,None])
        near,opposite=d<=torch.pi/4,d>torch.pi/2
    else:
        d=((centers+.5)*.8-y.norm(dim=-1)[:,None]).abs()
        near,opposite=d<=1,d>2
    loss=(F.cross_entropy(logits,bins(y,angular))+
          F.binary_cross_entropy_with_logits(close,near.float())+
          F.binary_cross_entropy_with_logits(far,opposite.float()))
    if kind=='direction' and ab is not None and len(ab[0]):
        loss=loss+.4*F.softplus(-margin(logits,y,ab)).mean()
    return loss

def make(kind):
    return JointSearch() if kind=='joint' else AxisNet(kind!='range')

def fit(kind,tr,val):
    x,y,ok=[v.to(t.DEVICE) for v in tr]
    a,b,c=[v.to(t.DEVICE) for v in val]
    ab=pairs(y)
    assert len(ab[0])>0
    states=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        net=make(kind).to(t.DEVICE)
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.03)
        best=np.inf
        for i in range(1,401):
            ids=torch.randint(len(x),(48,),device=x.device)
            matched=None
            if kind in ('direction','unmatched'):
                j=torch.randint(len(ab[0]),(12,),device=x.device)
                ids=torch.cat([ids[:24],ab[0][j],ab[1][j]])
                matched=(torch.arange(24,36,device=x.device),torch.arange(36,48,device=x.device))
            z=torch.cat([x[ids],ok[ids,None]],1).unflatten(-1,(24,24))
            v=y[ids].clone()
            for k in (0,1):
                if rng.random()<.5:
                    z=z.flip(-1-k);v[:,k]*=-1
            if rng.random()<.5:z=z.transpose(-1,-2);v=v.flip(1)
            z=z.flatten(2)
            loss=objective(net,kind,z[:,:-1],v,z[:,-1],matched)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            if i%40==0:
                with torch.no_grad():score=objective(net,kind,a,b,c,pairs(b)).item()
                if score<best:
                    best=score;step=i
                    state={k:p.cpu().clone() for k,p in net.state_dict().items()}
        print(kind,seed,step,best,flush=True)
        states.append(state)
    return states

@torch.no_grad()
def predict(weights,kind,x):
    preds=[]
    for state in weights[kind]:
        net=make(kind)
        net.load_state_dict(state)
        preds.append(torch.stack(net.eval()(x)))
    return torch.stack(preds).mean(0)

def enhance(weights,x):
    parts=[x]
    for kind in ('direction','range'):
        scores,near,far=predict(weights,kind,x)
        ids=bins(t.GRID,kind=='direction')
        parts.append(torch.stack([scores.log_softmax(1)[:,ids]/4,near.sigmoid()[:,ids],far.sigmoid()[:,ids]],1))
    return torch.cat(parts,1)

def choose(weights,x,z):
    pred=predict(weights,'joint',x)
    dec=t.ts.load_decoder()
    trials=[]
    for geom in (.35,.7,1.1,1.6):
        for risk in (0.,.6,1.2,2.):
            for bearing in (.3,.8,1.6,2.5):
                cfg=(geom,risk,bearing)
                idx,_=rank(pred,dec,cfg)
                m,_=t.measure(idx,z)
                opp=(gap(angle(t.GRID[idx[:,0]]),angle(z['target'][:,-1]))>torch.pi/2).float().mean().item()
                cost=m['p90']+.45*m['median']+4*m['over6']+2*opp-4*m['first']-4*m['any3']-2*m['valid']-3*m['clear_hit']
                trials.append((cost,cfg,m))
    _,cfg,m=min(trials,key=lambda row:row[0])
    save('choice.json',dict(params=cfg))
    save('validation.json',m)
    print(cfg,m,flush=True)

def train():
    verify()
    assert not (OUT/'lock.json').exists()
    tr=train_inputs()
    z=data('val');val=pack(z)
    print('matched pairs',len(pairs(tr[1])[0]),len(pairs(val[1])[0]),flush=True)
    weights={}
    for kind in ('direction','unmatched','range'):
        weights[kind]=fit(kind,tr,val)
    x=enhance(weights,tr[0]);v=enhance(weights,val[0])
    weights['joint']=fit('joint',(x,*tr[1:]),(v,*val[1:]))
    torch.save(weights,OUT/'weights.pt')
    choose(weights,v,z)
    save('lock.json',hashes())

if __name__=='__main__':
    torch.set_num_threads(3)
    train()
