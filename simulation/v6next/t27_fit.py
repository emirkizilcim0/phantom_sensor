"""T27 trains on T23 development data and cross-fitted T26 posteriors."""
import json,sys
import torch
import numpy as np
from torch.nn import functional as F
import t26_eval as prior
from models.sector_priority import SectorPriority
from t26_fit import dev,polar_features,predict,t
from t25_fit import G
from t26_sectors import funnels,area,covered,XY,polar,diff,R,A
OUT=prior.OUT.parent/'transfer_27'
BASE=prior.BASE.parent/'transfer_27'
def save(name,d):
    (OUT/name).write_text(json.dumps(d,indent=2,default=float,allow_nan=False))

def inputs(x,ids,p,fs):
    # Sector summaries from observed radio maps, scan features and the learned posterior.
    a,w,l,h=np.moveaxis(fs,2,0)
    theta=(np.arange(A)+.5)*2*np.pi/A
    r=np.arange(R)*.5
    off=diff(theta,a[...,None])
    # Integrate the fraction of each polar cell inside the sector.
    angle=np.clip((np.deg2rad(w[...,None]/2)-off)*A/(2*np.pi)+.5,0,1)
    radial=(np.minimum((r+.5)**2,h[...,None]**2)-np.maximum(r**2,l[...,None]**2)).clip(min=0)/(r+.25)
    masks=torch.tensor((radial[...,None]*angle[:,:,None,:]).reshape(len(x),2,-1)).float()
    post=torch.tensor(p).float().flatten(1)
    joint=masks*post[:,None]
    mass=joint.sum(2)
    grid=polar_features(x).flatten(2).transpose(1,2)
    def average(weight):
        return (weight/weight.sum(2,keepdim=True).clamp_min(1e-8))@grid
    size=np.deg2rad(w)*(h**2-l**2)/2
    geometry=torch.tensor(np.stack([w,l,h,size,size/size.sum(1,keepdims=True)],2)).float()
    u=torch.cat([geometry,mass[:,:,None],joint.amax(2,keepdim=True),average(masks),average(joint)],2)
    idx=torch.arange(len(x))[:,None]
    pts=XY[ids.numpy()]
    bearing,dist=polar(pts)
    links=(diff(a[:,:,None],bearing[:,None])<=np.deg2rad(w[:,:,None]/2)+1e-6)&(dist[:,None]>=l[:,:,None]-1e-6)&(dist[:,None]<=h[:,:,None]+1e-6)
    links=torch.tensor(links).float()
    assert links[:,0,0].all()
    context=F.avg_pool2d(x.unflatten(2,(24,24)),5,1,2).flatten(2)
    local=torch.cat([x,context],1).transpose(1,2)[idx,ids]
    v=torch.cat([local,links.transpose(1,2),links.transpose(1,2)@mass[:,:,None]],2)
    return u,v,links

def development(part):
    x,ids,_,y,ok,hard=dev(part)
    if part=='train':
        packs=[np.load(OUT/f'oof_{i}.npz') for i in range(4)]
        indices=np.concatenate([a['index'] for a in packs])
        assert np.array_equal(np.sort(indices),np.arange(len(x)))
        group=lambda k:np.concatenate([a[k] for a in packs])[indices.argsort()]
        assert np.array_equal(group('ids'),ids.numpy())
        p=group('posterior')
        fs=np.stack([group(k) for k in ('primary','secondary')],1)
    else:
        assert part=='val'
        p=predict(x);a=funnels(p,x,ids)
        fs=np.stack([a[k] for k in ('primary','secondary')],1)
    return inputs(x,ids,p,fs),ids,y,ok,fs,hard

def labels(ids,y,ok,fs):
    s=np.full(len(y),2)
    for k in (0,1):s[covered(fs[:,k],y.numpy())]=k
    d=(G[ids]-y[:,None]).norm(dim=2)
    c=torch.stack([d<2,d>6,d<1,ok.gather(1,ids),d/4],2)
    return torch.tensor(s),c

def objective(net,features,target):
    logits,c=net(*features)
    s,y=target
    cls=F.cross_entropy(logits,s)
    bce=F.binary_cross_entropy_with_logits(c[:,:,:4],y[:,:,:4])
    reg=F.smooth_l1_loss(c[:,:,4],y[:,:,4])
    rank=lambda z:z[:,:,0]-z[:,:,1]-.5*z[:,:,4]
    order=-(rank(y).softmax(1)*rank(c).log_softmax(1)).sum(1).mean()
    return cls+bce+reg+.4*order

def train():
    assert not (OUT/'weights.pt').exists()
    f,i,y,ok,fs,hard=development('train')
    targets=labels(i,y,ok,fs)
    val,iv,yv,ov,fv,_=development('val')
    tv=labels(iv,yv,ov,fv)
    states=[];log=[]
    for seed in (2721,2731,2741,2751,2761):
        torch.manual_seed(seed)
        net=SectorPriority(f[0].shape[-1],f[1].shape[-1])
        for x,mu,sd in [(f[0],net.u,net.us),(f[1],net.v,net.vs)]:
            mu.copy_(x.mean((0,1)));sd.copy_(x.std((0,1)).clamp_min(.005))
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.06)
        best=float('inf')
        for k in range(1,401):
            idx=torch.multinomial(1.+.4*hard.float(),64,replacement=True)
            loss=objective(net.train(),[x[idx] for x in f],[a[idx] for a in targets])
            opt.zero_grad();loss.backward();opt.step()
            if k%10==0:
                with torch.no_grad():cost=objective(net.eval(),val,tv).item()
                if cost<best:
                    best=cost;epoch=k
                    state={a:b.clone() for a,b in net.state_dict().items()}
        states.append(state);log.append([seed,epoch,best]);print(log[-1],flush=True)
    torch.save(states,OUT/'weights.pt');save('training.json',log)

@torch.no_grad()
def infer(features):
    results=[]
    for state in torch.load(OUT/'weights.pt',map_location='cpu',weights_only=True):
        net=SectorPriority(len(state['u']),len(state['v']))
        net.load_state_dict(state)
        a,b=net.eval()(*features)
        results.append((a.softmax(1),torch.cat([b[:,:,:4].sigmoid(),b[:,:,4:]],2)))
    return tuple(torch.stack(r).mean(0) for r in zip(*results))

def choices(ids,pred,links,policy):
    s,c=pred
    delta,protect,bonus,margin=policy
    pick=(s[:,1]>s[:,0]+delta).long()
    idx=torch.arange(len(ids))
    hit,miss,close,clear,err=c.unbind(2)
    score=hit-1.4*miss+.25*close+protect*clear-.5*err+bonus*links[idx,pick]
    score[:,0]+=margin
    order=torch.arange(3).expand_as(ids).clone()
    order.scatter_(1,score.argmax(1,keepdim=True),-1)
    return pick.numpy(),ids.gather(1,order.argsort(1))

def select():
    assert not (OUT/'choice.json').exists()
    f,ids,y,ok,fs,hard=development('val')
    pred=infer(f)
    target,_=labels(ids,y,ok,fs)
    def point(q):
        d=(G[q[:,0]]-y).norm(dim=1).numpy()
        return np.array([(d<2).mean(),(d<1).mean(),-(d>6).mean(),ok.gather(1,q[:,:1]).float().mean().item(),
                         -np.median(d),-np.percentile(d,90),-(d[hard]>6).mean()])
    base=point(ids)
    best=[]
    for delta in (0.,.05,.1,.15):
        for protect in (0.,.5,1.):
            for bonus in (0.,.1,.25):
                for margin in (0.,.15,.35,.55):
                    cfg=[delta,protect,bonus,margin]
                    k,q=choices(ids,pred,f[2],cfg)
                    if not k.sum() or torch.equal(ids,q):continue
                    gain=point(q)-base
                    hits=(target.numpy()==k).mean()-(target.numpy()==0).mean()
                    merit=(gain+np.minimum(gain,0))@np.array([4,1,6,1,.3,.3,1])
                    best.append((hits,merit,cfg,gain.tolist()))
    hits,merit,cfg,gain=max(best)
    result=dict(policy=cfg,sector_gain=hits,center_gain=gain,base_center=base.tolist(),base_sector=(target.numpy()==0).mean())
    print(result);save('choice.json',result)
if __name__=='__main__':
    torch.set_num_threads(2);train();select()
