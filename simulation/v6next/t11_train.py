"""Export frozen T10 for CPU inference, train a temporal residual and activity head."""
import sys,time,warnings,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import t10_model as t
from t11_data import BASE,OUT,w,check
from models import temporal_search as ts
from models import walk_sensing as ws

class Front(nn.Module):
    def __init__(self):
        super().__init__()
        prop,radio=t.setup()
        self.prop=nn.ModuleList(prop)
        self.radio=nn.ModuleList(radio)
        self.stand=nn.ModuleList(t.ensemble('stand'))
        self.gates=nn.ModuleList(t.ensemble('gate'))

    def map_features(self,m):
        base,old=t.s.encode(self.prop,m)
        new=torch.stack([net(m.flip(dims)).view(-1,24,24).flip(dims).flatten(1)
               for net in self.stand for dims in ((),(-1,),(-2,),(-1,-2))]).mean(0).sigmoid()
        return base,(old+new)/2

    def radio_features(self,base,x,tx):
        u,feat=t.evidence(self.radio,x,tx,base)
        trust=torch.stack([net(feat) for net in self.gates]).mean(0)
        return u*trust,feat,trust

    def forward(self,m,x,tx):
        base,valid=self.map_features(m)
        return base,valid,*self.radio_features(base,x,tx)

@torch.no_grad()
def export():
    lock=w.read(t.OUT/'lock.json')
    for name,h in lock['files'].items():
        if name.endswith('.pt'):
            assert hashlib.sha256((t.OUT/name if (t.OUT/name).exists() else t.OLD/name).read_bytes()).hexdigest()==h
    net=Front().eval()
    torch.manual_seed(17)
    args=(torch.rand(1,2,96,96),torch.rand(1,400,52),torch.rand(1,2))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',torch.jit.TracerWarning)
        frozen=torch.jit.freeze(torch.jit.trace(net,args))
    frozen.save(str(OUT/'encoder.pt'))
    torch.save(dict(kernel=torch.stack([n.cover.weight for n in net.prop]).mean(0),tail=t.load('tail'),
                    clearance=lock['valid'],penalty=lock['penalty']),OUT/'decode.pt')
    # Independent inputs exercise tracing and the shared decoder.
    test=ts.StoppedSearch('t10')
    for _ in range(6):
        m,x,tx=(torch.rand_like(v) for v in args)
        a,b=net.map_features(m)
        delta,feat=t.evidence(net.radio,x,tx,a)
        ix,_=t.predict(net.prop,t.load('tail'),dict(base=a,delta=delta,old=b,new=b,feat=feat),
                       net.gates,lock['valid'],lock['penalty'])
        result=test.observe(m.numpy(),x[0].numpy(),tx.numpy())
        assert np.array_equal(result['centres'],ws.XY[ix[0]])
        for v,u in zip(net(m,x,tx),test.encoder(m,x,tx)):torch.testing.assert_close(v,u)
    print('Verified T10 export.')

def render_input(r,k,draw):
    name=r['name']
    with np.load(BASE/f'{name}.npz') as z,np.load(BASE/f'{name}_tx{k}.npz') as a:
        assert np.array_equal(z['tx'][k],a['tx'])
        m=t.s.scan(z['ranges'],name)
        tx=z['tx'][k]-z['s']
        y=np.load(BASE/f'{name}_long.npz')['paths'][:,[399,599,799]]-z['s']
        c=a['clean'];e=a['empty']
        gen=np.random.default_rng([r['seed'],k,draw])
        streams=np.concatenate([c,np.broadcast_to(e[:,None],c.shape)])
        sigma=np.tile(.02*e.mean(1),2)
        x=np.abs(streams+sigma[:,None,None]*gen.standard_normal(streams.shape,dtype=np.float32))
        return m,x.astype('f'),tx.astype('f'),y.astype('f')

@torch.no_grad()
def features(part,draw=0):
    dst=BASE/f'inputs_{part}_{draw}.pt'
    if dst.exists():return torch.load(dst,map_location='cpu',weights_only=True)
    front=Front().eval()
    rows=w.read(OUT/(part+'.json'))
    masks=t.s.OUT
    t.s.BASE=BASE
    ok=torch.tensor(np.stack([t.s.layout(r)[3] for r in rows])).repeat_interleave(40,0)
    t.switch(True)
    old=torch.load(ws.HOME/'listen.pt',map_location='cpu',weights_only=True)
    assert old['head']=='wifi'
    wifi=ws.load_heads(old['wifi'])
    guard=torch.load(ws.HOME/'interference.pt',map_location='cpu',weights_only=True)
    veto=ws.load_heads(guard['models'])
    buf=[]
    for r in rows:
        for k in range(2):
            m,x,tx,y=render_input(r,k,draw)
            b,v=front.map_features(torch.tensor(m[None]))
            tx=torch.tensor(tx).expand(20,-1)
            xx=np.stack([x[:,i:i+400] for i in range(0,401,50)],axis=1)
            desc=ws.describe(xx.reshape(-1,400,52)).reshape(20,9,-1)
            score=ws.score(wifi,ws.context(desc)[:,-1])
            blocked=ws.score(veto,ws.spectrum(xx[:,-1]))>=guard['threshold']
            d,f,g=front.radio_features(b.expand(60,-1),torch.tensor(xx[:,::4].reshape(60,400,52)),tx.repeat_interleave(3,0))
            features=torch.cat([f.reshape(20,3,-1),torch.tensor(desc[:,::4].copy())],2)
            buf.append(dict(base=b.expand(20,-1),valid=v.expand(20,-1),tx=tx,
                 feat=features,delta=d.reshape(20,3,-1),trust=g.reshape(20,3),y=torch.tensor(y).repeat(2,1,1),
                 occupied=torch.arange(20)<10,blocked=torch.tensor(blocked),legacy=torch.tensor(score)))
    result={k:torch.cat([u[k] for u in buf]) for k in buf[0]}
    result['ok']=ok
    assert all(torch.isfinite(x).all() for x in result.values())
    torch.save(result,dst)
    return result

def train():
    ds=[features('train',i) for i in range(2)]
    a={k:torch.cat([v[k] for v in ds]) for k in ds[0]}
    valid=features('val')
    # All model selection is confined to training and validation buildings.
    x=a['feat'];y=a['y'];grid=t.s.G
    occ=a['occupied']
    dist=(grid[None,None]-y[:,:,None]).norm(dim=-1)
    targets=(-dist.square()/.7).softmax(-1)
    nets=[]
    for seed in (32,67,311):
        torch.manual_seed(seed)
        net=ts.Temporal(x.size(-1))
        net.mu.copy_(x.mean((0,1)));net.sd.copy_(x.std((0,1)).clamp_min(1e-4))
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.025)
        best=float('inf')
        for step in range(1,501):
            j=torch.randint(len(x),(48,))
            presence,radio=net(x[j],a['delta'][j],a['tx'][j])
            logits=a['base'][j,None]+radio
            bce=F.binary_cross_entropy_with_logits(presence,occ[j,None].expand(-1,3).float())
            ce=-(logits.log_softmax(-1)*targets[j]).sum(-1)
            loss=ce[occ[j]].mean()+.65*bce
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            if step%50==0:
                with torch.no_grad():
                    p,r=net(valid['feat'],valid['delta'],valid['tx'])
                    yv=valid['occupied']
                    labels=torch.cdist(valid['y'][:,-1],grid).argmin(1)
                    metric=F.cross_entropy((valid['base']+r[:,-1])[yv],labels[yv])+.65*F.binary_cross_entropy_with_logits(p[:,-1],yv.float())
                    if metric.item()<best:
                        best=metric.item();chosen=step
                        state={k:v.clone() for k,v in net.state_dict().items()}
        net.load_state_dict(state)
        nets.append(net.eval())
        print(seed,chosen,round(best,3),flush=True)
    with torch.no_grad():
        p,_=ts.temporal(nets,valid['feat'],valid['delta'],valid['tx'])
        thresholds=torch.quantile(p[~valid['occupied']].sigmoid(),.95,dim=0,interpolation='higher').tolist()
    torch.save(dict(models=[n.state_dict() for n in nets],thresholds=thresholds),OUT/'temporal.pt')
    print('thresholds',thresholds)

def hashes():
    paths=[OUT/x for x in ('encoder.pt','decode.pt','temporal.pt','PLAN.md','train.json','val.json')]
    paths+=list(Path(__file__).parent.glob('t11_*.py'))+[Path(ts.__file__)]
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

if __name__=='__main__':
    torch.set_num_threads(3)
    if sys.argv[1]=='export':export()
    elif sys.argv[1]=='train':
        assert not (OUT/'lock.json').exists()
        train()
