"""Delayed fusion. The gate only sees forecasts made without its own training positions."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import familiar_run as R
from familiar_plan import OUT

EXPERTS = ['geometry','map','v6']


def subset(ds, select):
    return {k:v if k in ('map','geometry') else v[select] for k,v in ds.items()}


def train_fold(name, sample, train, valid, steps, fold, budget):
    torch.manual_seed(R.SEED)
    net = R.Localizer(name).cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.002)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.001,total_steps=R.STEPS,pct_start=.1)
    ix = torch.arange(48,device='cuda')
    for step,ids in enumerate(sample[:steps],1):
        if step%150==1:
            budget.check(15)
        pred, cls = net(R.features(train,net,ids))
        err = pred - train['tgt'][ids]
        rel = err.reshape(-1,4,2)
        loss = (F.smooth_l1_loss(err,torch.zeros_like(err)) + .6*F.smooth_l1_loss(rel,rel.roll(1,1))
                + .1*F.cross_entropy(cls[ix,train['ri'][ids]],train['q'][ids]))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),3)
        opt.step()
        sch.step()
    return R.predict(net,valid)


class Gate(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.weights = nn.Sequential(nn.Linear(n*2,12), nn.GELU(), nn.Linear(12,n), nn.Softmax(-1))

    def forward(self,xy):
        w = self.weights(xy.flatten(1)/4)
        return (w[:,:,None]*xy).sum(1)


def fit_gate(features, target):
    torch.manual_seed(141)
    x,y = torch.from_numpy(features),torch.from_numpy(target)
    gate = Gate(x.shape[1])
    opt = torch.optim.AdamW(gate.parameters(),lr=.008)
    for _ in range(400):
        loss = (gate(x)-y).norm(dim=-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return gate.eval()


def main():
    torch.set_num_threads(2)
    R.configure_budget()
    folder = OUT/'late'
    folder.mkdir(exist_ok=False)
    data, _ = R.D.preflight()
    steps = {k:torch.load(R.CHECK/f'{k}.pt',map_location='cpu',weights_only=True)['step'] for k in EXPERTS}
    with R.GB.Budget('familiar01 cross-fit',160) as bud:
        bud.watchdog()
        b = R.D.L.Bank(data,'cuda')
        ds = R.D.ThreeStops(b,'cuda').generate(data,'train',bud)
        ds['map'] = b.maps[:,2].float()
        ds['geometry'] = torch.cat([b.stops[:,:3].flatten(1)/5,b.tx/5,b.t_end[:,:3]/60],1)
        ri,q = ds['rows'][:,:2].long().T.cpu().numpy()
        folds = np.array([R.D.SPLIT[R.D.NAMES[i]]['train'].index(j)%4 for i,j in zip(ri,q)])
        oof = np.full((len(q),3,2),np.nan,dtype='float32')
        for fold in range(4):
            held = folds==fold
            tr,va = subset(ds,~held),subset(ds,held)
            rng = np.random.default_rng(164+fold)
            idx = np.empty((R.STEPS,12,4),int)
            groups = rng.integers(10,size=idx.shape[:2])
            for i in range(10):
                roomq = q[~held]
                candidates = (ri[~held]==i)
                cells = np.stack([np.flatnonzero(candidates&(roomq==j)) for j in np.unique(roomq[candidates])])
                n = (groups==i).sum()
                pick = rng.random((n,len(cells))).argsort(1)[:,:4]
                idx[groups==i] = cells[pick,rng.integers(cells.shape[1],size=(n,4))]
            sample = torch.tensor(idx.reshape(-1,48),device='cuda')
            for j,k in enumerate(EXPERTS):
                oof[held,j] = train_fold(k,sample,tr,va,steps[k],fold,bud)
                print('fold',fold,k,steps[k],'remaining',round(bud.left()),flush=True)
            del tr,va
        target = ds['tgt'].cpu().numpy()
        assert np.isfinite(oof).all()
    np.savez_compressed(folder/'oof.npz',xy=oof,targets=target,folds=folds,ri=ri,q=q)
    gates = {n:fit_gate(oof[:,:n],target) for n in (2,3)}
    for n,g in gates.items():
        torch.save(g.state_dict(),folder/f'gate{n}.pt')
    with torch.no_grad():
        for part in ('l1','l2'):
            f = np.load(OUT/f'{part}.npz')
            x = torch.tensor(np.stack([f[k] for k in EXPERTS],1))
            out = dict(context=gates[2](x[:,:2]).numpy(),fusion=gates[3](x).numpy(),
                       weights=gates[3].weights(x.flatten(1)/4).numpy())
            for kind in ('swap','off'):
                x[:,2] = torch.tensor(f['v6_'+kind])
                out['fusion_'+kind] = gates[3](x).numpy()
            np.savez_compressed(folder/f'{part}.npz',**out)


if __name__ == '__main__':
    main()
