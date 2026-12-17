"""Train on whole buildings. All checkpoints and choices are locked before test inference."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import transfer_model as M
from transfer_plan import OUT, PARTS
from transfer_data import dataset
from transfer_trace import budget

SEEDS=(711,923)
KINDS=['map','geometry','context','only','shared','shared_aug','v6','v6_aug']
CK=OUT/'models'


def save(path,obj):
    with path.open('x') as f:
        json.dump(obj,f,indent=2)


def median(y,xy):
    err=torch.linalg.vector_norm(xy-y,dim=1)
    side=y[:,1]>0
    w=torch.where(side,.5/side.sum(),.5/(~side).sum()).double()
    v,idx=torch.sort(err)
    return float(v[torch.searchsorted(w[idx].cumsum(0),w.sum()/2)])


def batches(ds,seed,steps,only):
    rng=np.random.default_rng(seed)
    if only:
        left=ds['target'][:,1].cpu().numpy()>0
        ids=np.stack([rng.choice(np.flatnonzero(left==s),(steps,24)) for s in [True,False]],2)
        return torch.tensor(ids.reshape(steps,48),device='cuda'),None
    # Each batch includes mirrored replicas of 12 same-room pairs.
    rows=ds['rows']
    groups=rng.integers(len(PARTS['train']),size=(steps,12))
    ix=np.empty((steps,12,2),int)
    for i in range(len(PARTS['train'])):
        a=np.flatnonzero(rows[:,0]==i)
        cells=np.stack([a[rows[a,1]==q] for q in np.unique(rows[a,1])])
        n=(groups==i).sum()
        pos=rng.random((n,len(cells))).argsort(1)[:,:2]
        ix[groups==i]=cells[pos,rng.integers(cells.shape[1],size=(n,2))]
    version=2*rng.integers(2,size=(steps,12,1,1))+np.arange(2)[None,None,:,None]
    return tuple(torch.as_tensor(x.reshape(steps,48),device='cuda') for x in
                 (np.repeat(ix[:,:,None,:],2,2),np.repeat(version,2,3)))


def build(kind):
    if kind in KINDS[:3]:
        return M.Spatial(kind)
    if kind=='only':
        return M.CSIOnly()
    return M.Radio(kind.split('_')[0])


def load(kind,seed):
    model=build(kind)
    model.load_state_dict(torch.load(CK/f'{kind}_{seed}.pt',map_location='cpu',weights_only=True)['weights'])
    return model.cuda().eval()


@torch.no_grad()
def prepare(ds,context=None):
    maps,poses,signs=M.transformed(ds)
    result=dict(maps=maps,poses=poses,signs=signs)
    if context is not None:
        f=context.features(maps.flatten(0,1),poses.flatten(0,1)).unflatten(0,maps.shape[:2])
        result.update(features=f,base=context.score(f).squeeze(-1))
    return result


@torch.no_grad()
def predict(net,ds,cache,key='x',heat=False):
    net.eval()
    if isinstance(net,M.CSIOnly):
        return torch.cat([net(x.float()) for x in ds[key].split(128)]),None
    spatial=isinstance(net,M.Spatial)
    r=ds['ri']
    total=0.
    for v in range(4):
        if spatial:
            score=net(cache['maps'][v],cache['poses'][v])
        else:
            logits=[]
            for i in range(0,len(r),128):
                sel=slice(i,i+128)
                x=ds[key][sel].float()
                if v&2:
                    x=x.flip(1)
                j=r[sel]
                correction=net(x,cache['poses'][v,j],cache['features'][v,j])
                logits.append(cache['base'][v,j]+correction)
            score=torch.cat(logits)
        total=total+M.to_canonical(score,v).softmax(1)*.25
    xy=total@M.centres().to(r.device)
    if spatial:
        xy=xy[r]
        if heat:
            total=total[r]
    return xy,total if heat else None


def fit(kind,seed,tr,va,train_cache,val_cache,bud):
    torch.manual_seed(seed)
    net=build(kind).cuda()
    spatial=isinstance(net,M.Spatial)
    only=kind=='only'
    steps=600 if spatial else 1050
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.005)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.003 if spatial else .0015,total_steps=steps,pct_start=.12)
    ids,versions=batches(tr,seed,steps,only)
    xy=M.centres().cuda()
    best=float('inf')
    curve=[]
    c=train_cache
    for j,idx in enumerate(ids):
        if j%100==0:
            bud.check(15)
        net.train()
        y=tr['target'][idx]
        if only:
            pred=net(tr['x'][idx].float())
            loss=F.smooth_l1_loss(pred,y)
        else:
            v=versions[j]
            ri=tr['ri'][idx]
            y=y*c['signs'][v]
            p=c['poses'][v,ri]
            if spatial:
                logits=net(c['maps'][v,ri],p)
            else:
                x=tr['aug' if kind.endswith('_aug') else 'x'][idx].float()
                x=torch.where((v>=2)[:,None,None,None],x.flip(1),x)
                correction=net(x,p,c['features'][v,ri])
                logits=c['base'][v,ri]+correction
            target=M.bins(y)
            pred=logits.softmax(1)@xy
            loss=F.cross_entropy(logits,target)+.4*(pred-y).norm(dim=1).mean()
            if not spatial:
                # Compare which member of a matched pair better explains each coordinate.
                paired=correction.view(-1,2,correction.shape[-1])
                val=paired.gather(2,target.view(-1,1,2).expand(-1,2,2))
                margin=val[:,0,0]+val[:,1,1]-val[:,1,0]-val[:,0,1]
                loss=loss+.6*F.softplus(-margin).mean()+.004*correction.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
        opt.step()
        sch.step()
        if j+1 in ((50,100,200,300,450,600) if spatial else (100,300,600,850,1050)):
            estimate,_=predict(net,va,val_cache)
            score=median(va['target'],estimate)
            assert np.isfinite(score) and torch.isfinite(loss)
            curve.append(dict(step=j+1,median=score,loss=float(loss.detach())))
            if score<best:
                best=score
                torch.save(dict(weights=net.state_dict(),step=j+1,median=score,kind=kind,seed=seed),
                           CK/f'{kind}_{seed}.pt')
    print('val',kind,seed,round(best,3),'remaining',round(bud.left()),flush=True)
    save(CK/f'{kind}_{seed}.json',curve)
    return predict(load(kind,seed),va,val_cache)[0]


def train():
    gb=budget()
    CK.mkdir(exist_ok=False)
    paths=[OUT/'PROTOCOL.md',OUT/'split.json',*sorted(Path(__file__).parent.glob('transfer_*.py'))]
    save(OUT/'hashes.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    with gb.Budget('transfer fit',380) as b:
        b.watchdog()
        tr,va=dataset('train',b),dataset('val',b)
        outputs={k:[] for k in KINDS}
        for seed in SEEDS:
            for i,k in enumerate(KINDS):
                if i in (0,4):
                    ctx=load('context',seed) if i else None
                    ct,cv=prepare(tr,ctx),prepare(va,ctx)
                outputs[k].append(fit(k,seed,tr,va,ct,cv,b))
        val={k:torch.stack(v).mean(0) for k,v in outputs.items()}
        scores={k:median(va['target'],v) for k,v in val.items()}
        np.savez_compressed(OUT/'val.npz',target=va['target'].cpu().numpy(),rows=va['rows'],
                            **{k:v.cpu().numpy() for k,v in val.items()})
        selection=dict(val=scores,baseline=min(KINDS[:3],key=scores.get),primary=min(KINDS[4:],key=scores.get),
                       trainmean=tr['target'].mean(0).tolist())
        save(OUT/'choice.json',selection)
        print('locked',selection,flush=True)


if __name__=='__main__':
    train()
