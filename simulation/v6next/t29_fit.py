"""Train on T23 development buildings with T24 and T26 cross-fitted predictions."""
import json,sys,numpy as np,torch
from torch.nn import functional as F
from t28_final import truth_maps,point_metrics,check_points
from t28_policy import one,covered,reference,arc_sums,area,XY,G,spatial_input,tf,t,dev,predict
from models.sector_correction import JointCorrection,make_features
from models.funnel import contains
OUT=tf.OUT.parent/'transfer_29'
BASE=tf.BASE.parent/'transfer_29'

def save(name,r):
    (OUT/name).write_text(json.dumps(r,indent=2,allow_nan=False,default=float))

def sector(p,x,ids):
    budget=area(reference(x,ids))
    return np.stack([one(arc_sums(prob),b,XY[i])[1] for prob,b,i in zip(p,budget,ids[:,0].numpy())])

def geometry(ids,fs):
    original=XY[ids[:,0].numpy()].astype(float)
    u=np.arange(-8,9)*.30
    offsets=np.stack(np.meshgrid(u,u),2).reshape(-1,2)
    offsets=offsets[np.argsort(np.linalg.norm(offsets,axis=1),kind='stable')]
    points=original[:,None]+offsets
    allowed=covered(np.repeat(fs,len(offsets),axis=0),points.reshape(-1,2)).reshape(len(ids),-1)
    others=XY[ids[:,1:].numpy()].astype(float)
    gap=np.linalg.norm(points[:,:,None]-others[:,None],axis=3).min(2)
    allowed&=(abs(points).max(2)<6.9001)&(gap>.59)
    assert allowed[:,0].all()
    return points,allowed

def physical(maps,points):
    tags=[]
    assert len(points)==8*len(maps)
    for j,(origin,res,m,s0) in enumerate(maps):
        x,y=np.moveaxis(np.floor((points[8*j:8*j+8]+s0-origin)/res).astype(int),-1,0)
        h,w=m.shape
        v=(x>=0)&(y>=0)&(x<w)&(y<h)
        v[v]=m[y[v],x[v]]>.30
        tags.append(v)
    return np.concatenate(tags)

def inputs(x,ids,p):
    fs=sector(p,x,ids)
    points,allowed=geometry(ids,fs)
    augmented=spatial_input(x,torch.tensor(p).float())
    feat=make_features(augmented,G,torch.tensor(points).float(),G[ids[:,1:]])
    assert torch.isfinite(feat).all()
    return dict(ids=ids.numpy(),sector=fs,points=points,allowed=allowed,feat=feat)

def development(part):
    x,ids,_,y,ok,hard=dev(part)
    if part=='train':
        groups=[]
        for k in range(4):
            with np.load(OUT/f'fold{k}.npz') as pack:
                assert not set(pack['index']//8)&set(pack['train']//8)
                groups.append(dict(pack))
        ix=np.concatenate([g['index'] for g in groups])
        assert np.array_equal(np.sort(ix),np.arange(len(x)))
        def get(key):return np.concatenate([g[key] for g in groups])[ix.argsort()]
        x[:,42:44]=torch.tensor(get('prob'))
        ids=torch.tensor(get('ids'));p=get('posterior')
    else:
        assert part=='val'
        p=predict(x)
    d=inputs(x,ids,p)
    maps=truth_maps(tf.BASE,t.w.read(tf.OUT/(part+'.json')))
    v=physical(maps,d['points'])
    assert np.array_equal(v[:,0],ok.numpy()[np.arange(len(x)),d['ids'][:,0]])
    d.update(valid=v,y=y.double().numpy(),ok=ok.numpy(),hard=hard.numpy())
    return d

def targets(d):
    a=d['points'];y=d['y']
    dist=np.linalg.norm(a-y[:,None],axis=-1)
    other=np.linalg.norm(XY[d['ids'][:,1:]]-y[:,None],axis=-1).min(1)
    hit=dist<2
    safe=d['valid']
    joint=safe&hit
    labels=[joint,safe,hit,dist>6,dist<1,dist/5,hit&(other[:,None]>=2)]
    for mark in (joint,hit,safe):
        labels.extend([mark&~mark[:,:1],~mark&mark[:,:1]])
    return torch.tensor(np.stack(labels,2)).float()

def loss(raw,y):
    binary=F.binary_cross_entropy_with_logits(raw,y.clamp(0,1),reduction='none')
    binary[:,:,5]=F.smooth_l1_loss(raw[:,:,5],y[:,:,5],reduction='none')
    weight=raw.new_tensor([4.,2.,2.,1.,.7,1.,1.,1.6,1.6,1.,1.,1.,1.])
    return (binary*weight).sum(2).mean()

def fit():
    assert not (OUT/'weights.pt').exists()
    tr=development('train');va=development('val')
    x=tr['feat'];y=targets(tr);vy=targets(va)
    train_mask=torch.tensor(tr['allowed'])
    val_mask=torch.tensor(va['allowed'])
    vals=x[train_mask]
    mean=vals.mean(0);std=vals.std(0).clamp_min(.03)
    states=[];history=[]
    for seed in (2901,2911,2921,2931,2941):
        torch.manual_seed(seed)
        net=JointCorrection(mean,std)
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.05)
        best=np.inf
        for step in range(1,601):
            row=torch.randint(len(x),(32,))
            idx=torch.multinomial(train_mask[row].float(),47,replacement=True)
            idx=F.pad(idx,(1,0))
            h=row[:,None]
            z=net(x[h,idx])
            cost=loss(z,y[h,idx])
            opt.zero_grad(set_to_none=True);cost.backward();opt.step()
            if step%20==0:
                with torch.no_grad():
                    value=loss(net(va['feat'])[val_mask][None],vy[val_mask][None]).item()
                if value<best:
                    best=value;epoch=step;state={k:q.detach().clone() for k,q in net.state_dict().items()}
        print(seed,epoch,best,flush=True)
        history.append([seed,epoch,best]);states.append(state)
    torch.save(states,OUT/'weights.pt')
    save('training.json',history)

@torch.no_grad()
def infer(d):
    preds=[]
    for st in torch.load(OUT/'weights.pt',weights_only=True,map_location='cpu'):
        net=JointCorrection(st['mean'],st['scale'])
        net.load_state_dict(st)
        r=net.eval()(d['feat'])
        p=r.sigmoid();p[:,:,5]=r[:,:,5]
        preds.append(p.numpy())
    return np.stack(preds)
if __name__=='__main__':
    torch.set_num_threads(3);fit()
