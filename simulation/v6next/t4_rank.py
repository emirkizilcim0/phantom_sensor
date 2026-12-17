"""Region ranking from same-room, same-motion CSI contrasts. No analytic location prediction."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from t4_rooms import OUT,read,save,budget

SEEDS=(411,740)
class RegionNet(nn.Module):
    """Each candidate queries all five listens. No rank ID, no model-generated teacher."""
    def __init__(self):
        super().__init__()
        self.register_buffer('mu',torch.zeros(68))
        self.register_buffer('sd',torch.ones(68))
        self.embed=nn.Sequential(nn.Linear(68,32),nn.SiLU(),nn.Linear(32,12))
        self.loc=nn.Sequential(nn.Linear(4,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,12))
        self.pool=nn.Sequential(nn.Linear(24,16),nn.SiLU(),nn.Linear(16,12,bias=False))
    def forward(self,x,st,tx,candidates):
        normalized=((x-self.mu)/self.sd).clamp(-7,7)
        z=self.embed(normalized)-self.embed(torch.zeros_like(normalized))
        z=self.pool(torch.cat([z,z-z.mean(1,keepdim=True)],-1))
        q=candidates[:,:,None]
        offsets=torch.cat([q-st[:,None],(q-tx[:,None,None]).expand(-1,-1,5,-1)],-1)
        h=self.loc(offsets/3.)
        s=(h*z[:,None]).sum((-1,-2))
        return s-s.mean(-1,keepdim=True)

def tensors(d,variant,device):
    T=lambda x:torch.tensor(x,dtype=torch.float32,device=device)
    r=d['rows']
    rid=torch.tensor(r[:,0],dtype=torch.long,device=device)
    x=T(d[variant])
    y=T(d['y'])
    p=T(d['proposals'])[rid]
    st=T(d['st'])[rid]
    tx=T(d['tx'])[rid]
    err=(p-y[:,None]).norm(dim=-1)
    return x,y,p,st,tx,err

def groups(rows):
    return [np.where((rows[:,0]==i)&(rows[:,3]==m))[0] for i in np.unique(rows[:,0]) for m in range(4)]

@torch.no_grad()
def votes(nets,x,st,tx,c):
    scores=[]
    for net in nets:
        for flip in [False,True]:
            order=[1,0] if flip else [0,1]
            for sx,sy in [(1,1),(1,-1),(-1,1),(-1,-1)]:
                a=c.new_tensor([sx,sy])
                scores.append(net(x,st[...,order]*a,tx[...,order]*a,c[...,order]*a))
    return torch.stack(scores).mean(0)

def paired_indices(d):
    """Each comparison uses two sites with different best candidates, both covered."""
    r=d['rows']
    y=d['y']
    e=np.linalg.norm(d['proposals'][r[:,0].astype(int)]-y[:,None],axis=-1)
    k=e.argmin(1)
    eligible=(e.min(1)<2)&((e<2).sum(1)==1)
    pairs=[]
    for g in groups(r):
        j=g[eligible[g]]
        if len(j):
            a,b=np.where(k[j,None]<k[j][None])
            if len(a):pairs.append(np.stack([j[a],j[b],k[j[a]],k[j[b]]],1))
    return np.concatenate(pairs).T

def differences(z,pair):
    a,b,i,j=pair
    return z[a,i]-z[a,j]+z[b,j]-z[b,i]

def fit(d,v,kind,seed,clock,dev):
    path=OUT/f'{kind}_{seed}.pt'
    assert not path.exists()
    torch.manual_seed(seed)
    x,y,p,st,tx,err=tensors(d,kind,dev)
    vx,vy,vp,vs,vt,ve=tensors(v,kind,dev)
    pair=torch.tensor(paired_indices(v),device=dev)
    g=groups(d['rows'])
    table=torch.tensor(np.stack([np.resize(i,512) for i in g]),device=dev)
    net=RegionNet().to(dev)
    net.mu.copy_(x.mean((0,1)))
    net.sd.copy_(x.std((0,1)).clamp_min(.001))
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    history=[]
    best=1e10
    for step in range(1,1501):
        # Twelve observations per group, each a different draw from one room and motion class.
        group=torch.randint(len(g),(16,1),device=dev)
        index=table[group,torch.randint(512,(16,12),device=dev)]
        ii=index.flatten()
        sign=(torch.randint(2,(16,1,2),device=dev)*2.-1).expand(-1,12,2).reshape(-1,2)
        order=[1,0] if step%2==0 else [0,1]
        def transform(u):return u[...,order]*(sign if u.ndim==2 else sign[:,None])
        # Auxiliary within-room site task shares all weights with the region picker.
        other=y[index][:,None].expand(-1,12,-1,-1).reshape(-1,12,2)
        query=torch.cat([p[ii],other],1)
        scores=net(x[ii],transform(st[ii]),transform(tx[ii]),transform(query))
        z=scores.view(16,12,15)
        centered=z-z.mean(1,keepdim=True)
        region=centered[:,:,:3].flatten(0,1)
        target=err[ii]
        # Supervise the true hit for each proposal. Ignore pairs where the proposals tie.
        win=(target<2.).float()
        diff=win[:,:,None]-win[:,None,:]
        pred=region[:,:,None]-region[:,None,:]
        region_loss=(F.softplus(-diff*pred)*diff.abs()).sum()/diff.abs().sum().clamp_min(1.)
        aux=F.cross_entropy(centered[:,:,3:].reshape(-1,12),torch.arange(12,device=dev).repeat(16))
        loss=region_loss+.55*aux+.003*z.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        if step==1000:opt.param_groups[0]['lr']=.0005
        if step%100==0:
            clock.check(15)
            with torch.no_grad():
                s=votes([net],vx,vs,vt,vp)
                margin=differences(s,pair)
                cost=F.softplus(-margin).mean().item()
                acc=(margin>0).float().mean().item()
                history.append([step,cost,acc])
                if cost<best:
                    best=cost
                    torch.save(dict(state=net.state_dict(),step=step,val=[cost,acc]),path)
                if step%500==0:print(kind,seed,step,round(cost,4),round(acc,3),flush=True)
    save(OUT/f'curve_{kind}_{seed}.json',history)

def load(kind,device='cpu'):
    nets=[]
    for seed in SEEDS:
        n=RegionNet()
        n.load_state_dict(torch.load(OUT/f'{kind}_{seed}.pt',weights_only=True,map_location='cpu')['state'])
        nets.append(n.eval().to(device))
    return nets

@torch.no_grad()
def score(d,k,dev):
    x,_,p,st,tx,_=tensors(d,k,dev)
    nets=load('plant' if k=='plant' else 'natural',dev)
    return torch.cat([votes(nets,x[j:j+512],st[j:j+512],tx[j:j+512],p[j:j+512]) for j in range(0,len(x),512)]).cpu().numpy()

def calibrate(d,kind,dev):
    s=score(d,kind,dev)
    rid=d['rows'][:,0].astype(int)
    pr=d['prior'][rid]
    hits=np.linalg.norm(d['proposals'][rid]-d['y'][:,None],axis=2)<2
    grid=[]
    for gain in (0.,.125,.25,.5,1.,2.,4.,8.,16.):
        logits=pr+gain*s
        p=np.exp(logits-logits.max(1,keepdims=True))
        p/=p.sum(1,keepdims=True)
        ok=hits.any(1)
        cost=-np.log((p*hits).sum(1)[ok].clip(1e-9)).mean()
        grid.append([gain,float(cost),float(hits[np.arange(len(hits)),logits.argmax(1)].mean())])
    pair=paired_indices(d)
    return dict(accepted=min(grid,key=lambda x:x[1])[0],experimental=min(grid[1:],key=lambda x:x[1])[0],
                validation=grid,assignment=float((differences(s,pair)>0).mean()))

if __name__=='__main__':
    torch.set_num_threads(2)
    with budget().Budget('T4 fit rankers',90) as clock:
        clock.watchdog()
        d=dict(np.load(OUT/'train.npz'))
        v=dict(np.load(OUT/'val.npz'))
        result={}
        for kind in ('plant','natural'):
            for seed in SEEDS:fit(d,v,kind,seed,clock,'cuda')
            result[kind]=calibrate(v,kind,'cuda')
            print(kind,result[kind],flush=True)
        save(OUT/'rank_selection.json',result)
