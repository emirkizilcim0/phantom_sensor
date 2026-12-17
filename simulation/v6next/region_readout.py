"""Second, isolated building test of a learned 2 m search-region classifier."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import transfer_data as D
import transfer_train as T
from transfer_plan import OUT,PARTS
from region_plan import BASE,STORE,NAMES
from transfer_trace import budget


class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.decode=nn.Sequential(nn.Conv2d(1,8,3,padding=1),nn.SiLU(),
                                  nn.Conv2d(8,8,5,padding=2),nn.SiLU(),
                                  nn.Conv2d(8,1,3,padding=1))

    def forward(self,x):
        return self.decode(x.reshape(-1,1,24,24)*576).flatten(1)


@torch.no_grad()
def spatial_samples(part):
    # A single example per actual training site. No simulated radio traces enter this fit.
    rooms=[D.room(n,part) for n in PARTS[part]]
    maps=torch.as_tensor(np.stack([r['maps'][2] for r in rooms]),device='cuda',dtype=torch.float32)
    poses=torch.as_tensor(np.stack([np.vstack([r['stops'],r['tx']]) for r in rooms]),device='cuda',dtype=torch.float32)
    ds=dict(maps=maps,poses=poses,ri=torch.arange(len(rooms),device='cuda'))
    probs=torch.stack([T.predict(T.load('context',s),ds,T.prepare(ds),heat=True)[1] for s in T.SEEDS]).mean(0)
    grid=T.M.centres().cuda()
    x,y=[],[]
    for i,r in enumerate(rooms):
        sites=D.MAN['rooms'][r['room']]['keep']
        target=torch.tensor(r['positions'][sites],device='cuda',dtype=torch.float32)
        labels=((target[:,None]-grid).norm(dim=2)<=2).float()
        x.append(probs[i].expand(len(sites),-1))
        y.append(labels)
    return torch.cat(x),torch.cat(y)


def fit(seed,tr,va,bud):
    torch.manual_seed(seed)
    net=Readout().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.002)
    best=float('inf')
    curve=[]
    for step in range(1,501):
        idx=torch.randint(len(tr[0]),(64,),device='cuda')
        v=step%4
        x,y=[T.M.to_canonical(z[idx],v) for z in tr]
        loss=F.binary_cross_entropy_with_logits(net(x),y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step%50==0:
            bud.check(10)
            with torch.no_grad():
                val=float(F.binary_cross_entropy_with_logits(net(va[0]),va[1]))
            curve.append([step,val])
            if val<best:
                best=val
                torch.save(net.state_dict(),BASE/f'head{seed}.pt')
    T.save(BASE/f'head{seed}.json',curve)
    net.load_state_dict(torch.load(BASE/f'head{seed}.pt',weights_only=True))
    return net.eval()


@torch.no_grad()
def new_data(bud):
    # These bindings are confined to this separate process after all fitting is complete.
    split=json.loads((BASE/'split.json').read_text())
    assert set(NAMES)==set(split['rooms']) and not set(NAMES)&set(D.MAN['rooms'])
    D.MAN['rooms'].update(split['rooms'])
    D.CACHE=STORE
    D.NEW=STORE
    D.PARTS={**PARTS,'fresh':NAMES}
    rooms=[D.room(n,'fresh') for n in NAMES]
    rows,_=D.schedule(rooms,'fresh')
    rng=np.random.default_rng(819263)
    rows[:,4]=rng.uniform(0,2*np.pi,len(rows))
    rows[:,5]=rng.uniform(15,30,len(rows))
    bank=D.L.Bank(rooms,'cuda')
    sim=D.Simulation(bank,'cuda')
    ds={}
    for i in range(0,len(rows),24):
        bud.check(10)
        for k,v in sim.simulate(rows[i:i+24],812500000+i*4,'fresh').items():
            if k not in ds:
                ds[k]=v.new_empty(len(rows),*v.shape[1:])
            ds[k][i:i+24]=v
    ri,q,donor=torch.tensor(rows[:,:3].T,dtype=torch.long,device='cuda')
    ds.update(ri=ri,target=bank.pos[ri,q],alt=bank.pos[ri,donor],rows=rows,
              maps=bank.maps[:,2].float(),poses=torch.cat([bank.stops[:,:3],bank.tx[:,None]],1))
    return ds


@torch.no_grad()
def test(heads,bud):
    choice=json.loads((OUT/'choice.json').read_text())
    d=new_data(bud)
    result=dict(rows=d['rows'],target=d['target'].cpu().numpy(),donor=d['alt'].cpu().numpy(),
                maps=d['maps'].byte().cpu().numpy(),poses=d['poses'].cpu().numpy())
    probs={}
    for seed in T.SEEDS:
        ctx=T.load('context',seed)
        c=T.prepare(d,ctx)
        radio=T.load(choice['primary'],seed)
        for k in ('context','fusion','swap','off'):
            bud.check(10)
            _,p=T.predict(ctx if k=='context' else radio,d,c,k if k in ('swap','off') else 'x',True)
            probs.setdefault(k,[]).append(p)
    grid=T.M.centres().cuda()
    for k,hs in probs.items():
        p=torch.stack(hs).mean(0)
        scores=torch.stack([h(p).sigmoid() for h in heads]).mean(0)
        assert torch.isfinite(scores).all() and (p.sum(1)-1).abs().max()<1e-5
        result[k+'_mean']=(p@grid).cpu().numpy()
        result[k]=grid[scores.argmax(1)].cpu().numpy()
        if k in ('context','fusion'):
            result[k+'_pred']=scores.cpu().numpy()
            result[k+'_heat']=p.cpu().numpy()
    np.savez_compressed(BASE/'outputs.npz',**result)
    print('held-out readout predictions',len(d['ri']),flush=True)


if __name__=='__main__':
    assert not (BASE/'outputs.npz').exists()
    with budget().Budget('region fit and independent inference',95) as bud:
        bud.watchdog()
        tr,va=spatial_samples('train'),spatial_samples('val')
        assert len(tr[0])==406 and len(va[0])==246
        heads=[fit(seed,tr,va,bud) for seed in T.SEEDS]
        print('both heads locked',flush=True)
        test(heads,bud)
