"""Learn radio reweighting of scan proposals with same-stop contrast and distance supervision."""
import sys,time,json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import t9_search as s
from t9_data import BASE,OUT,w

SEEDS=(805,1207,909)
def radio(part,dev,supplement=False):
    # Each group shares building, stop and Tx. No reference signal leaves the simulator.
    groups=[]
    for r in w.read(OUT/(part+'.json')):
        name=r['name']
        z=np.load(BASE/f'{name}.npz')
        for k in (0,1):
            a=np.load(BASE/f'{name}_tx{k}.npz')
            assert str(a['digest'])==r['digest'] and np.array_equal(a['tx'],z['tx'][k])
            groups.append((a['clean'],a['empty'],z['tx'][k]-z['s'],z['paths'][:,-1]-z['s']))
    if supplement:
        assert part=='train'
        import t8p2_learn as old
        rows=old.build('walk12')
        for u in sorted(set(r['room'] for r in rows)):
            sub=[r for r in rows if r['room']==u]
            sub=[sub[i%len(sub)] for i in range(10)]
            groups.append((np.stack([r['clean']['A'][-1] for r in sub]),
                           np.stack([r['empty']['A'][-1] for r in sub]),sub[0]['tx'],np.stack([r['y'] for r in sub])))
    return tuple(torch.tensor(np.stack(col),device=dev,dtype=torch.float32) for col in zip(*groups))

class Radio(nn.Module):
    """One amplitude input. Auxiliary logit is part of the candidate scoring path."""
    def __init__(self):
        super().__init__()
        self.temporal=nn.Sequential(nn.Conv1d(52,24,9,2,4),nn.SiLU(),nn.Conv1d(24,24,9,2,4),
                                     nn.SiLU(),nn.Conv1d(24,24,7,2,3),nn.SiLU())
        self.project=nn.Sequential(nn.Linear(48,24),nn.SiLU(),nn.Linear(24,8),nn.Tanh())
        self.near=nn.Linear(8,1)
        self.cross=nn.Sequential(nn.Linear(12,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))

    def forward(self,x,tx,points,context=False):
        # Mean normalisation within this four-second observation only.
        z=x/x.mean((-1,-2),keepdim=True).clamp_min(1e-12)
        z=torch.asinh(20*(z-z.mean(1,keepdim=True)))
        h=self.temporal(z.transpose(1,2))
        emb=self.project(torch.cat([h.mean(-1),h.std(-1)],1))
        if context:emb=emb*0
        near=self.near(emb)
        geo=torch.stack([(points-tx[:,None]).norm(dim=2),points.norm(dim=2),
                         tx.norm(dim=1,keepdim=True).expand(-1,points.size(1))],-1)/3.
        f=torch.cat([emb,near],1)[:,None].expand(-1,points.shape[1],-1)
        return self.cross(torch.cat((geo,f),-1)).squeeze(-1),near.flatten()

def observed(c,empty,gen,no_person=False):
    clean=empty[...,None,:].expand_as(c) if no_person else c
    return (clean+.02*empty.mean(-1)[...,None,None]*torch.randn(c.shape,device=c.device,generator=gen)).abs()

def fit(data,seed,variant):
    torch.manual_seed(seed)
    clean,empty,tx,y=data
    dev=tx.device
    gen=torch.Generator(device=dev).manual_seed(seed)
    net=Radio().to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    n=clean.size(1)
    identity=torch.arange(n,device=dev).repeat(6)
    for step in range(700):
        if step==540:opt.param_groups[0]['lr']=.0005
        j=torch.randint(len(tx),(6,),generator=gen,device=dev)
        x=observed(clean[j],empty[j],gen).flatten(0,1)
        candidates=y[j].repeat_interleave(n,0)
        score,logit=net(x,tx[j].repeat_interleave(n,0),candidates,variant=='context')
        # Correct pairing has to win against all other endpoints at the same robot and Tx.
        loss=F.cross_entropy(score,identity)
        if variant=='near':
            d=(y[j]-tx[j,None]).norm(dim=-1).flatten()
            target=(d<3.5).float()
            weight=torch.where((d-3.5).abs()<.3,.25,1.)
            loss=loss+.65*F.binary_cross_entropy_with_logits(logit,target,weight=weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        if step in (249,449,699):
            torch.save(net.state_dict(),OUT/f'radio_{variant}_{seed}_{step+1}.pt')
    print(variant,seed,round(loss.detach().item(),3),flush=True)

def train():
    tic=time.time()
    data=radio('train','cuda',True)
    print('groups',len(data[0]),flush=True)
    for variant in ('near','plain','context'):
        for seed in SEEDS:
            fit(data,seed,variant)
    print('train seconds',time.time()-tic,flush=True)

def load(variant,step,dev):
    nets=[]
    for seed in SEEDS:
        net=Radio()
        net.load_state_dict(torch.load(OUT/f'radio_{variant}_{seed}_{step}.pt',map_location='cpu',weights_only=True))
        nets.append(net.eval().to(dev))
    return nets

@torch.no_grad()
def adjustment(nets,x,tx,context=False):
    # Centre each model's logits across cells. Absolute offsets carry no information.
    a,b=[],[]
    for net in nets:
        score,l=net(x,tx,s.G.to(tx).expand(len(x),-1,-1),context)
        a.append(score-score.mean(1,keepdim=True));b.append(l)
    return torch.stack(a).mean(0),torch.stack(b).mean(0)

@torch.no_grad()
def infer(proposals,fusion,img,x,tx,gain,standing=.2,context=False):
    logp,ok=s.encode(proposals,img)
    delta,near=adjustment(fusion,x,tx,context)
    posterior=logp+gain*delta
    picks=s.decode(proposals,posterior,ok,standing)
    return s.G.to(tx)[picks],posterior.softmax(1),near.sigmoid()

if __name__=='__main__':
    torch.set_num_threads(3)
    train()
