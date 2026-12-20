"""Transfer 17. Train corrections without fourth-window data or simulator features."""
from pathlib import Path
import hashlib,json
from unittest.mock import patch
import torch
from torch.nn import functional as F
import numpy as np
import t16_fit as u
from t16_fit import f,t,N
from models.instant_search import InstantSearch,ranked

OUT=u.OUT.parent/'transfer_17'
BASE=u.BASE.parent/'transfer_17'
def save(name,v):
    (OUT/name).write_text(json.dumps(v,indent=2,default=float,allow_nan=False))

def data(part,old=False):
    if part=='train':
        root,base=(t.OUT,t.BASE) if old else (f.OUT,f.BASE)
    else:root,base=OUT,BASE
    with patch.object(f,'OUT',root),patch.object(f,'BASE',base):
        z=f.data(part)
    maps=[]
    for row in t.w.read(root/(part+'.json')):
        name=row['name']
        with np.load(base/(name+'_trip.npz')) as a:
            maps.append(np.stack([t.ev.t.tr.t.s.scan(v,name+str(k)) for k,v in enumerate(a['ranges'])]))
    z['scan']=F.avg_pool2d(torch.tensor(np.stack(maps)).flatten(0,1),4).unflatten(0,(-1,3)).repeat_interleave(N,0)
    return z

def blind(z):return {k:z[k] for k in (*t.KEYS,'scan')}

@torch.no_grad()
def inputs(z):
    dec=t.ts.load_decoder()
    x,a,b=f.features(z)
    cfg=t.w.read(f.OUT/'settings.json')
    states=torch.load(f.OUT/'risk.pt',weights_only=True,map_location='cpu')
    out=f.ensemble(states,x)
    q,p,r=f.decide(out,dec,cfg['params'])
    warn=r>cfg['risk_quartiles'][2]
    coords=t.GRID.reshape(1,1,24,24,2)+(z['tx']-z['tx'][:,-1:])[:,:,None,None]
    def align(v):
        return F.grid_sample(v.flatten(0,1),coords.flatten(0,1)/6.9,align_corners=True).reshape(len(x),-1,576)
    radio=align(z['radio'][:,:,None].unflatten(-1,(24,24)).clamp(-4,4))
    base=align(((z['base'][:,:,None].unflatten(-1,(24,24))+6)/4).clamp(-3,2)).flip(1)
    scan=align(z['scan'])
    aux=torch.stack([out[1].sigmoid(),out[2].sigmoid(),out[3].sigmoid(),out[4]/2],1)
    fields=torch.cat([x,radio,base,scan,aux],1)
    assert fields.shape==(len(x),30,576) and torch.isfinite(fields).all()
    return fields,warn,dict(T12=a,T14=b,T15=(q,p))

def training_data(z):
    x,w,experts=inputs(blind(z))
    d=(t.GRID-z['target'][:,-1,None]).norm(dim=-1)
    return x,torch.stack([d,z['ok'].float(),z['connected'].float()],1),w,experts

def objective(net,x,y,warning):
    logits,clear,risk,hit,err=net(x)
    d,valid,conn=y.unbind(1)
    target=(-d.square()/.55).softmax(1)
    density=-(target*logits.log_softmax(1)).sum(1)
    def bce(z,a):return F.binary_cross_entropy_with_logits(z,a.float(),reduction='none')
    near=.3+x[:,9]+x[:,12]
    aux=(1.5*bce(clear,.9*valid+.1*conn)+1.6*bce(risk,d>6)+1.5*bce(hit,d<2)
         +F.smooth_l1_loss(err,d/4,reduction='none'))
    cost=density+(near*aux).mean(1)
    return (cost*(1+warning.float())).mean()

def fit(train,val):
    x,y,w=[a.to(t.DEVICE) for a in train[:3]]
    v,l,h=[a.to(t.DEVICE) for a in val[:3]]
    states=[]
    for seed in (1701,1711,1721):
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        net=InstantSearch().to(t.DEVICE)
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.03)
        best=np.inf
        for i in range(1,601):
            j=torch.randint(len(x),(48,),device=t.DEVICE)
            z=torch.cat([x[j],y[j]],1).unflatten(-1,(24,24))
            for k in (-1,-2):
                if rng.random()<.5:z=z.flip(k)
            if rng.random()<.5:z=z.transpose(-1,-2)
            z=z.flatten(2)
            loss=objective(net,z[:,:30],z[:,30:],w[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            if i%40==0:
                with torch.no_grad():score=objective(net,v,l,h).item()
                if score<best:
                    best=score;chosen=i
                    state={k:a.cpu().clone() for k,a in net.state_dict().items()}
        print(seed,chosen,best,flush=True)
        states.append(state)
    return states

@torch.no_grad()
def ensemble(states,x):
    preds=[]
    for state in states:
        net=InstantSearch()
        net.load_state_dict(state)
        preds.append(torch.stack(net.eval()(x)))
    return torch.stack(preds).mean(0)

def resolve(pred,dec,w,b,cfg):
    idx,p=ranked(pred,dec,cfg['params'])
    if cfg['warnings_only']:
        idx=torch.where(w[:,None],idx,b[0])
        p=torch.where(w[:,None],p,b[1])
    risk=pred[2].sigmoid().gather(1,idx[:,:1]).flatten()
    return idx,p,risk

def choose(states,val,z):
    x,_,w,experts=val
    pred=ensemble(states,x)
    dec=t.ts.load_decoder()
    trials=[]
    for mode in (True,False):
        for floor in (.3,.6,.9,1.3,1.8):
            for penalty in (.3,.7,1.2,1.8,2.5):
                cfg=dict(params=(penalty,floor),warnings_only=mode)
                idx,p,risk=resolve(pred,dec,w,experts['T14'],cfg)
                m,_=t.measure(idx,z)
                cost=m['p90']+.4*m['median']+5*m['over6']-4*m['first']-5*m['any3']-2*m['valid']-4*m['clear_hit']
                trials.append((cost,cfg,m,risk))
    _,cfg,m,risk=min(trials,key=lambda q:q[0])
    cfg['bins']=np.quantile(risk.numpy(),[.25,.5,.75]).tolist()
    save('choice.json',cfg)
    report={k:t.measure(row[0],z)[0] for k,row in experts.items()}
    report['T17']=m
    print(cfg,report,flush=True)
    save('validation.json',report)

def lock():
    here=Path(__file__)
    files=[here,here.with_name('t17_data.py'),here.with_name('t17_eval.py'),here.parents[2]/'models/instant_search.py',
           u.OUT/'lock.json',*[OUT/k for k in ('PLAN.md','val.json','models.pt','choice.json')]]
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

def verify():
    u.verify()
    assert u.lock()==t.w.read(u.OUT/'lock.json')

if __name__=='__main__':
    torch.set_num_threads(3)
    verify()
    assert not (OUT/'lock.json').exists()
    a=data('train',True);b=data('train')
    z={k:torch.cat([a[k],b[k]]) for k in a}
    train=training_data(z)
    v=data('val')
    val=training_data(v)
    print(len(z['tx']),len(v['tx']),int(train[2].sum()),int(val[2].sum()),flush=True)
    states=fit(train,val)
    torch.save(states,OUT/'models.pt')
    choose(states,val,v)
    save('lock.json',lock())
