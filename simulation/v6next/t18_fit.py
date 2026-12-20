"""T18 train, validation and immutable evaluation settings."""
import sys,json,hashlib
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F
import t17_fit as s
from t17_fit import t,f,N
from models.fallback_search import Fallback,condition,rank

OUT=s.OUT.parent/'transfer_18'
BASE=s.BASE.parent/'transfer_18'
def save(name,d):
    (OUT/name).write_text(json.dumps(d,default=float,indent=2,allow_nan=False))

def data(part):
    if part!='train':
        with patch.object(s,'OUT',OUT),patch.object(s,'BASE',BASE):
            return s.data(part)
    parts=[]
    for root,base in ((t.PREV,t.CACHE),(t.OUT,t.BASE),(f.OUT,f.BASE)):
        with patch.object(s,'OUT',root),patch.object(s,'BASE',base):
            parts.append(s.data('train'))
    return {k:torch.cat([p[k] for p in parts]) for k in parts[0]}

def verify():
    s.verify()
    assert s.lock()==t.w.read(s.OUT/'lock.json')

def lock():
    here=Path(__file__)
    files=[here,here.with_name('t18_eval.py'),here.with_name('t18_data.py'),here.parents[2]/'models/fallback_search.py',
           s.OUT/'lock.json',*[OUT/k for k in ('PLAN.md','val.json','models.pt','choice.json')]]
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

def loss(net,x,y):
    hit,stand,density=net(x).unbind(1)
    d,ok=y.unbind(1)
    labels=(d<2).float()
    focus=.25+x[:,34]
    bce=F.binary_cross_entropy_with_logits
    cost=focus*(bce(hit,labels,reduction='none')+bce(stand,ok,reduction='none'))
    target=labels*(.5+.5*ok)
    target=target/target.sum(1,keepdim=True).clamp_min(1)
    score=hit+.5*F.logsigmoid(stand)-.75*x[:,31]
    ranking=-(target*score.log_softmax(1)).sum(1)
    spatial=-((-d.square()/.6).softmax(1)*density.log_softmax(1)).sum(1)
    return (ranking+.4*spatial+cost.mean(1)+.2*(score.softmax(1)*x[:,31]).sum(1)).mean()

def fit(stage,x,y,v,l):
    x,y,v,l=[a.to(t.DEVICE) for a in (x,y,v,l)]
    states=[]
    for seed in (1801,1811,1821):
        torch.manual_seed(seed+stage)
        rng=np.random.default_rng(seed+stage)
        net=Fallback().to(t.DEVICE)
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.025)
        best=np.inf
        for i in range(1,481):
            j=torch.randint(len(x),(48,),device=t.DEVICE)
            z=torch.cat([x[j],y[j]],1).unflatten(-1,(24,24))
            for k in (-1,-2):
                if rng.random()<.5:z=z.flip(k)
            if rng.random()<.5:z=z.transpose(-1,-2)
            z=z.flatten(2)
            objective=loss(net,z[:,:36],z[:,36:])
            opt.zero_grad(set_to_none=True)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            if i%40==0:
                with torch.no_grad():score=loss(net,v,l).item()
                if score<best:
                    best=score;chosen=i
                    state={k:p.cpu().clone() for k,p in net.state_dict().items()}
        print(stage,seed,chosen,best,flush=True)
        states.append(state)
    return states

@torch.no_grad()
def ensemble(states,x):
    predictions=[]
    for state in states:
        net=Fallback()
        net.load_state_dict(state)
        predictions.append(net.eval()(x))
    return torch.stack(predictions).mean(0)

def pack(z):
    fields,_,experts=s.inputs(s.blind(z))
    baseline,p=experts['T14']
    d=(t.GRID-z['target'][:,-1,None]).norm(dim=-1)
    return dict(fields=fields,p=p,prev=baseline[:,:1],y=torch.stack([d,z['ok'].float()],1))

def eligible(a):
    miss=(a['y'][:,0].gather(1,a['prev'])>=2).all(1)
    x=condition(a['fields'],a['p'],a['prev'],t.ts.load_decoder())
    return x,miss

def select(x,pred,a,miss):
    best=-np.inf
    for mix in (.25,.5,.75,1.):
        for geom in (.1,.35,.7,1.1):
            for penalty in (.15,.5,1.):
                params=(mix,geom,penalty)
                pick=rank(x,pred,a['prev'],params)
                hit=a['y'][:,0].gather(1,pick).flatten()<2
                clear=a['y'][:,1].gather(1,pick).flatten()
                overlap=x[:,31].gather(1,pick)
                value=(hit[miss].float().mean()+.35*(hit*clear)[miss].mean()+.12*clear.mean()-.08*overlap.mean()).item()
                if value>best:best=value;choice=params
    return choice

def apply(fields,baseline,states,settings,no_penalty=False):
    prev=baseline[0][:,:1]
    dec=t.ts.load_decoder()
    for weights,cfg in zip(states,settings):
        x=condition(fields,baseline[1],prev,dec)
        params=list(cfg['params'])
        if no_penalty:params[2]=0
        pick=rank(x,ensemble(weights,x),prev,params)
        prev=torch.cat([prev,pick],1)
    return prev

def train():
    verify()
    assert not (OUT/'lock.json').exists()
    tr=pack(data('train'))
    z=data('val')
    va=pack(z)
    settings=[];states=[]
    for stage in (2,3):
        x,miss=eligible(tr);v,vm=eligible(va)
        print('stage',stage,int(miss.sum()),int(vm.sum()),flush=True)
        w=fit(stage,x[miss],tr['y'][miss],v[vm],va['y'][vm])
        pred=ensemble(w,v)
        cfg=select(v,pred,va,vm)
        for a,q,logits in [(tr,x,ensemble(w,x)),(va,v,pred)]:
            pick=rank(q,logits,a['prev'],cfg)
            a['prev']=torch.cat([a['prev'],pick],1)
        settings.append(dict(params=cfg,train=int(miss.sum()),validation=int(vm.sum())))
        states.append(w)
    torch.save(states,OUT/'models.pt')
    save('choice.json',settings)
    metrics=t.measure(va['prev'],z)[0]
    save('validation.json',metrics)
    print(settings,metrics,flush=True)
    save('lock.json',lock())

if __name__=='__main__':
    torch.set_num_threads(3)
    train()
