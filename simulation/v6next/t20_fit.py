"""Transfer 20. Learn upper-tail risk on development walks with frozen T19 axes."""
from pathlib import Path
import hashlib,json
from unittest.mock import patch
import torch
import torch.nn.functional as F
import t19_fit as m
from t19_fit import s,t
from t17_eval import load

OUT=m.OUT.parent/'transfer_20'
BASE=m.BASE.parent/'transfer_20'
ROUTES=('bend','line','stay')

def save(file,obj):
    (OUT/file).write_text(json.dumps(obj,indent=2,default=float,allow_nan=False))

def lock():
    m.verify()
    assert m.hashes()==t.w.read(m.OUT/'lock.json')
    files=[Path(__file__).with_name(f't20_{k}.py') for k in ('data','fit','eval')]
    files+=[OUT/p for p in ('PLAN.md','val.json','weights.pt','choice.json')]+[m.OUT/'lock.json']
    return {p.relative_to(Path(__file__).parents[2]).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

def data(part,route):
    with patch.object(s,'OUT',OUT),patch.object(s,'BASE',BASE/route):
        return s.data(part)

def enhance(weights,x):
    return m.enhance(dict(weights,direction=weights['unmatched']),x)

def loss(net,kind,x,y,ok,ab=None):
    logits,valid,hit,tail,opp,excess=net(x)
    grid=t.GRID.to(x.device)
    d=(grid-y[:,None]).norm(dim=-1)
    wrong=m.gap(m.angle(grid),m.angle(y)[:,None])>torch.pi/2
    ce=-((-d.square()/.62).softmax(1)*logits.log_softmax(1)).sum(1)
    def b(pred,label):return F.binary_cross_entropy_with_logits(pred,label.float(),reduction='none')
    # Learn expected overshoot, concentrating gradients on rare very long misses.
    target=(d-5).relu()/3
    aux=b(valid,ok)+2*b(hit,d<2)+2*b(tail,d>6)+b(opp,wrong)+3*(excess-target).square()
    return ce.mean()+((.3+x[:,9]+x[:,12])*aux).mean()

def train():
    assert not (OUT/'lock.json').exists()
    m.verify()
    assert m.hashes()==t.w.read(m.OUT/'lock.json')
    weights=load(m.OUT/'weights.pt')
    x,y,ok=m.train_inputs()
    tr=enhance(weights,x),y,ok
    z=data('val','bend')
    a,b,c=m.pack(z)
    v=enhance(weights,a)
    with patch.object(m,'objective',loss),patch.object(m,'SEEDS',(2001,2011,2021)):
        weights['joint']=m.fit('joint',tr,(v,b,c))
    torch.save(weights,OUT/'weights.pt')
    pred=m.predict(weights,'joint',v)
    dec=t.ts.load_decoder()
    trials=[]
    for clearance in (.5,1.,1.5):
        for risk in (1.,3.,5.,8.,12.):
            for direction in (0.,1.,2.):
                cfg=(clearance,risk,direction)
                ids,_=m.rank(pred,dec,cfg)
                r,_=t.measure(ids,z)
                cost=r['p90']+.35*r['median']+5*r['over6']-4*r['first']-4*r['any3']-3*r['clear_hit']-r['valid']
                trials.append((cost,cfg,r))
    _,cfg,r=min(trials,key=lambda a:a[0])
    save('choice.json',dict(params=cfg,validation=r))
    print(cfg,r,flush=True)

if __name__=='__main__':
    torch.set_num_threads(3)
    train()
