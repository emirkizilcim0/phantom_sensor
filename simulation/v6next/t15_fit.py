"""Frozen experts, independent fusion training, and validation-only operating choices."""
from pathlib import Path
from unittest.mock import patch
import hashlib,json,sys
import numpy as np
from scipy.ndimage import label
import torch
from torch.nn import functional as F
import t14_fit as t
from models.risk_fusion import RiskFusion, inputs, decide

OUT=t.OUT.parent/'transfer_15'
BASE=t.BASE.parent/'transfer_15'
N=t.N
def save(name,data):
    (OUT/name).write_text(json.dumps(data,default=float,indent=2,allow_nan=False))

def data(part,old=False):
    root,base=(t.OUT,t.BASE) if old else (OUT,BASE)
    with patch.object(t,'OUT',root),patch.object(t,'BASE',base):
        z=t.extract(part)
    connected=[]
    for row in t.w.read(root/(part+'.json')):
        with np.load(base/(row['name']+'.npz')) as a:
            comp,_=label(a['clear']>.30)
            ij=np.floor((t.XY+a['s']-a['origin'])/a['res']).astype(int)
            j,i=ij.T
            x,y=np.floor((a['s']-a['origin'])/a['res']).astype(int)
            ok=(i>=0)&(i<comp.shape[0])&(j>=0)&(j<comp.shape[1])
            ok[ok]=(comp[i[ok],j[ok]]==comp[y,x])&(comp[y,x]>0)
            connected.extend([ok]*N)
    z['connected']=torch.tensor(np.stack(connected))
    assert not (z['connected']&~z['ok']).any()
    return z

@torch.no_grad()
def expert(z,name='full'):
    states=torch.load(t.OUT/'focus.pt',weights_only=True,map_location='cpu')
    raw=t.forward(t.load(states[name],name=='full'),z)
    return t.decode(raw,z,t.w.read(t.OUT/'choice.json')[name]),raw

@torch.no_grad()
def features(z):
    a=t.baseline(z)
    b,out=expert(z)
    x=inputs(a[1],b[1],out,z['valid'],z['tx'],t.ts.load_decoder())
    assert x.shape==(len(z['tx']),14,576) and torch.isfinite(x).all()
    return x,a,b

def labels(z):
    d=(t.GRID-z['target'][:,-1,None]).norm(dim=-1)
    return torch.stack([d,z['ok'].float(),z['connected'].float()],1)

def objective(net,x,y):
    d,ok,conn=y.unbind(1)
    logits,stand,risk,hit,err,gate=net(x)
    target=(-d.square()/.62).softmax(1)
    density=-(target*logits.log_softmax(1)).sum(1).mean()
    def bce(a,b):return F.binary_cross_entropy_with_logits(a,b.float(),reduction='none')
    # Extra supervision on likely proposals plus balanced coverage of the whole grid.
    weight=.30+x[:,9]+x[:,12]
    costs=(1.8*bce(stand,.8*ok+.2*conn)+2*bce(risk,d>6)+bce(hit,d<2)
           +F.smooth_l1_loss(err,d/4,reduction='none'))
    return density+(costs*weight).mean()

def ensemble(states,x):
    preds=[]
    for state in states:
        net=RiskFusion()
        net.load_state_dict(state)
        preds.append(torch.stack(net.eval()(x)))
    return torch.stack(preds).mean(0)

def fit(x,y,v,vy):
    x,y,v,vy=[a.to(t.DEVICE) for a in (x,y,v,vy)]
    states=[]
    for seed in (1501,1521,1541):
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        net=RiskFusion().to(t.DEVICE)
        opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.02)
        best=np.inf
        for step in range(1,601):
            j=torch.randint(len(x),(48,),device=t.DEVICE)
            a=torch.cat([x[j],y[j]],1).unflatten(-1,(24,24))
            for dim in (-1,-2):
                if rng.random()<.5:a=a.flip(dim)
            if rng.random()<.5:a=a.transpose(-1,-2)
            a=a.flatten(2)
            loss=objective(net,a[:,:14],a[:,14:])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            if step%40==0:
                with torch.no_grad():value=objective(net,v,vy).item()
                if value<best:
                    best=value
                    saved={k:q.cpu().clone() for k,q in net.state_dict().items()}
                    chosen=step
        states.append(saved)
        print(seed,chosen,best,flush=True)
    return states

def hashes():
    here=Path(__file__)
    paths=[here,here.with_name('t15_eval.py'),here.with_name('t15_data.py'),here.parents[2]/'models/risk_fusion.py',
           t.OUT/'lock.json',*[OUT/f for f in ('PLAN.md','train.json','val.json','risk.pt','settings.json')]]
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

@torch.no_grad()
def choose(states,val,x,a,b):
    out=ensemble(states,x)
    dec=t.ts.load_decoder()
    trials=[]
    for floor in (.8,1.25,1.75,2.5,3.5):
        for risk in (.4,.8,1.2,1.8,2.5,3.5):
            idx,p,s=decide(out,dec,(floor,risk))
            m,d=t.measure(idx,val)
            cost=(m['p90']+.45*m['median']+4*m['over6']-4*m['valid']
                  -4*m['first']-3*m['any3']-4*m['clear_hit'])
            trials.append((cost,(floor,risk),m,s.numpy()))
    _,params,m,signal=min(trials,key=lambda q:q[0])
    conf=dict(params=params,risk_quartiles=np.quantile(signal,[.25,.5,.75]).tolist())
    save('settings.json',conf)
    report=dict(T12=t.measure(a[0],val)[0],T14=t.measure(b[0],val)[0],T15=m)
    save('validation.json',report)
    print(conf,report)

def train():
    assert not (OUT/'lock.json').exists()
    assert t.hashes()==t.w.read(t.OUT/'lock.json')
    train=data('train')
    prior=data('val',True)
    z={k:torch.cat((train[k],prior[k])) for k in train}
    val=data('val')
    x=features(z)[0]
    v,a,b=features(val)
    print('fusion training',len(x),len(v),t.DEVICE,flush=True)
    states=fit(x,labels(z),v,labels(val))
    torch.save(states,OUT/'risk.pt')
    choose(states,val,v,a,b)
    save('lock.json',hashes())

if __name__=='__main__':
    torch.set_num_threads(3)
    train()
