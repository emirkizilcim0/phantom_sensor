"""Develop the wide candidate ranker. No access to transfer 30 test data."""
import json,sys
from pathlib import Path
import torch
import numpy as np
from torch.nn import functional as F
import t29_fit as base
from t29_fit import G,XY,tf,t,spatial_input,predict,dev,sector,covered
from models.wide_selector import WideSelector,features,SCAN_COLUMNS
OUT=base.OUT.parent/'transfer_30'
BASE=base.BASE.parent/'transfer_30'

def save(k,v):
    (OUT/k).write_text(json.dumps(v,indent=2,allow_nan=False,default=float))

def pool(ids,fs):
    # Exact physical grid coordinates after float32 storage. Reject any short move.
    first=XY[ids[:,0]].astype(float)
    shift=np.linalg.norm(first[:,None]-XY.astype(float)[None],axis=2)
    mask=covered(np.repeat(fs,len(XY),axis=0),np.tile(XY.astype(float),(len(ids),1))).reshape(shift.shape)
    assert mask[np.arange(len(ids)),ids[:,0]].all()
    allowed=mask&(shift>=2.4)
    counts=allowed.sum(1)
    candidate=np.broadcast_to(ids[:,:1],(len(ids),counts.max()+1)).copy()
    for i,n in enumerate(counts):candidate[i,1:n+1]=np.flatnonzero(allowed[i])
    return candidate,np.arange(candidate.shape[1])[None]<=counts[:,None]

def inputs(x,ids,p,fixed=None):
    if fixed is None:
        fs=sector(p,x,ids)
        ids=ids.numpy()
    else:
        fs=fixed['sector'];ids=fixed['ids']
    candidates,allowed=pool(ids,fs)
    x=spatial_input(x,torch.tensor(p).float())
    feat=features(x,G,torch.tensor(ids),torch.tensor(candidates))
    assert torch.isfinite(feat).all() and feat.shape[-1]==103
    return dict(ids=ids,sector=fs,candidates=candidates,allowed=allowed,feat=feat)

def development(part):
    x,ids,_,y,ok,hard=dev(part)
    if part=='train':
        packs=[]
        for k in range(4):
            with np.load(base.OUT/f'fold{k}.npz') as z:
                assert not set(z['index']//8)&set(z['train']//8)
                packs.append(dict(z))
        order=np.concatenate([a['index'] for a in packs])
        assert np.array_equal(np.sort(order),np.arange(len(x)))
        def get(k):return np.concatenate([a[k] for a in packs])[order.argsort()]
        x[:,42:44]=torch.tensor(get('prob'))
        ids=torch.tensor(get('ids'));p=get('posterior')
    else:
        assert part=='val'
        p=predict(x)
    d=inputs(x,ids,p)
    d.update(y=y.double().numpy(),ok=ok.numpy(),hard=hard.numpy())
    return d

def targets(d):
    j=d['candidates']
    dist=np.linalg.norm(XY[j].astype(float)-d['y'][:,None],axis=-1)
    safe=np.take_along_axis(d['ok'],j,axis=1)
    close=dist<2
    joint=safe&close
    far=dist>6
    # 0:6 per-candidate. 6:12 pair gains and losses. 12: relative distance.
    labels=[far,close,joint,safe,dist<1,dist/5]
    for good in (~far,close,joint):
        labels.extend([good&~good[:,:1],~good&good[:,:1]])
    labels.append(dist<dist[:,:1])
    return torch.tensor(np.stack(labels,axis=2)).float()

def loss(z,y,mask):
    a=F.binary_cross_entropy_with_logits(z,y.clamp(0,1),reduction='none')
    a[:,:,5]=F.smooth_l1_loss(z[:,:,5],y[:,:,5],reduction='none')
    weights=z.new_tensor([3.,2.,2.,1.,.5,2.,2.,2.,1.,1.,1.,1.,1.])
    a=(a*weights).sum(2)
    return ((a*mask).sum(1)/mask.sum(1)).mean()

def cols(d,kind):
    return d['feat'] if kind=='full' else d['feat'][:,:,SCAN_COLUMNS]

def fit():
    tr=development('train');v=development('val')
    print('pool sizes',*[np.percentile(a['allowed'].sum(1),[0,50,100]) for a in (tr,v)],flush=True)
    mask=torch.tensor(tr['allowed'])
    vy=targets(v);y=targets(tr)
    vm=torch.tensor(v['allowed'])
    history={}
    for kind in ('full','scan'):
        assert not (OUT/(kind+'.pt')).exists()
        x=cols(tr,kind);vx=cols(v,kind)
        mean=x[mask].mean(0);std=x[mask].std(0).clamp_min(.03)
        states=[];log=[]
        for seed in (3001,3011,3021,3031,3041):
            torch.manual_seed(seed)
            net=WideSelector(mean,std)
            opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.045)
            best=np.inf
            for step in range(1,501):
                row=torch.randint(len(x),(32,))
                sel=torch.multinomial(mask[row].float(),31,replacement=True)
                sel=F.pad(sel,(1,0))
                z=net(x[row[:,None],sel])
                target=y[row[:,None],sel]
                cost=loss(z,target,torch.ones_like(sel))
                opt.zero_grad(set_to_none=True);cost.backward();opt.step()
                if step%20==0:
                    with torch.no_grad():
                        val=loss(net(vx),vy,vm).item()
                    if val<best:
                        best=val;epoch=step;state={k:a.clone() for k,a in net.state_dict().items()}
            log.append([seed,epoch,best]);states.append(state)
            print(kind,log[-1],flush=True)
        torch.save(states,OUT/(kind+'.pt'))
        history[kind]=log
    save('training.json',history)

@torch.no_grad()
def infer(d,kind):
    out=[]
    for state in torch.load(OUT/(kind+'.pt'),weights_only=True,map_location='cpu'):
        net=WideSelector(state['mean'],state['std'])
        net.load_state_dict(state)
        raw=net.eval()(cols(d,kind))
        z=raw.sigmoid();z[:,:,5]=raw[:,:,5]
        out.append(z.numpy())
    return np.stack(out)

if __name__=='__main__':
    torch.set_num_threads(3);fit()
