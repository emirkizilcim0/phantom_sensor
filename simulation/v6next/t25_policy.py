"""Validation-only choices. Continuous sector endpoints are evaluated without grid rounding."""
import numpy as np
import torch
from t25_fit import G,dev,save,infer,OUT,labels,t
from models.walk_sensing import sector
from models.funnel import contains
from functools import lru_cache
XY=G.numpy()
PI=np.pi
def polar(x):return np.arctan2(x[...,1],x[...,0]),np.linalg.norm(x,axis=-1)
def diff(a,b):return abs((a-b+PI)%(2*PI)-PI)
def area(f):return np.deg2rad(f[:,1])*(f[:,3]**2-f[:,2]**2)/2
def covered(f,y):
    a,r=polar(y)
    return (diff(a,f[:,0])<=np.deg2rad(f[:,1]/2))&(r>=f[:,2])&(r<=f[:,3])
def reference(x,ids):
    fs=[sector(p,XY[i]) for p,i in zip((4*x[:,36]).softmax(1).numpy(),ids[:,0].numpy())]
    return np.array([[q[k] for k in ('direction','width_deg','near','far')] for q in fs])

def centers(o,ids,cfg):
    a,b,c,h=cfg
    _,ang,hit,risk,err=o
    value=a*ang.sigmoid()+b*hit.sigmoid()-c*risk.sigmoid()-.2*err
    z=value.gather(1,ids)
    z[:,0]+=h
    k=z.argmax(1)
    order=torch.arange(3).expand_as(ids).clone()
    order.scatter_(1,k[:,None],-1)
    result=ids.gather(1,order.argsort(1))
    assert torch.equal(result.sort(1).values,ids.sort(1).values)
    return result

def confidence(o,q):
    _,ang,hit,miss,err=o
    z=ang.sigmoid()+hit.sigmoid()-miss.sigmoid()-err*.25
    return z.gather(1,q[:,:1])[:,0]

def choose_rank(o,ids,y,ok):
    d,ang,hit,miss=labels(y).unbind(1)
    def metrics(q):
        i=torch.arange(len(q));j=q[:,0]
        e=d[i,j].numpy()
        return np.array([ang[i,j].mean(),hit[i,j].mean(),-miss[i,j].mean(),ok[i,j].float().mean(),
                         (e<1).mean(),-np.median(e),-np.percentile(e,90)])
    base=metrics(ids)
    trials=[]
    for a in (.5,1.,2.):
        for b in (.5,1.5):
            for c in (.5,1.5,3.):
                for h in (0.,.08,.18,.33,.5,.8):
                    cfg=[a,b,c,h]
                    q=centers(o,ids,cfg)
                    gain=metrics(q)-base
                    if torch.equal(q,ids):continue
                    trials.append((np.minimum(gain,0)@np.array([4,6,7,2,4,.2,.4])+gain@np.array([6,3,7,1,2,.35,.45]),cfg,gain.tolist()))
    score,cfg,gain=max(trials)
    print('validation rank',cfg,gain,flush=True)
    return cfg

# Render candidate angular bands from the neural spatial posterior.
# Sector integration is for display. No hidden map edges or target values enter.
def posterior(x,o,mix,temp):
    base=4*x[:,36]
    f=torch.lerp(base,o[0],float(mix))/temp
    return f.softmax(1).numpy()

def bank(prob,centers,budget,wide=False):
    # Integrate each candidate sector over the learned grid.
    # Accept only sectors that include the recommended first center.
    aa,rr=polar(XY.astype(float))
    ca,cr=polar(XY[centers[:,0].numpy()].astype(float))
    if wide:
        widths=[90,120,150,180,210,240,270,300,330,360]
        near=[0.,1.,2.,3.]
        far=[4.,5.,5.75,6.4,7.5,9.8]
    else:
        widths=[60,75,90,105,120,135,150]
        near=[0.,.75,1.5,2.25,3.,3.75,4.5]
        far=[None]
    choices=np.array([(w,l,u or 0.) for w in widths for l in near for u in far if not u or u>l])
    width,low,high=choices.T
    dirs=np.arange(36)*PI/18
    angular=diff(dirs[:,None],aa)
    # Fixed geometry for all examples. Only the radius budget varies.
    out=[]
    for i,p in enumerate(prob):
        r=high if wide else np.minimum(9.8,np.sqrt(low**2+2*budget[i]/np.deg2rad(width)))
        k=(low<=cr[i])&(r>=cr[i])
        w,l,u=width[k],low[k],r[k]
        d,j=np.where(diff(dirs[:,None],ca[i])<=np.deg2rad(w*.5))
        f=np.stack([dirs[d],w[j],l[j],u[j]],1)
        if not len(f):
            # Always feasible by centering on the recommended point.
            near0=np.sqrt(max(0,cr[i]**2-budget[i]/np.deg2rad(150)))
            far0=np.sqrt(near0**2+2*budget[i]/np.deg2rad(150))
            f=np.array([[ca[i],150.,near0,far0]])
            out.append((f,np.ones(1)))
            continue
        keep=(angular[d]<=np.deg2rad(f[:,1:2]/2))&(rr>=f[:,2:3])&(rr<=f[:,3:4])
        mass=(keep*p).sum(1)
        out.append((f,mass))
    return out

def select(bank,threshold=None):
    arr=[]
    for f,m in bank:
        if threshold is None:i=m.argmax()
        else:
            cost=np.where(m>=threshold,area(f)-.001*m,1e4-m)
            i=cost.argmin()
        arr.append(f[i])
    return np.stack(arr)

def funnels(x,o,q,base,cfg):
    mix,temp,threshold=cfg
    p=posterior(x,o,mix,temp)
    tight=select(bank(p,q,area(base)))
    wide=select(bank(p,q,None,True),threshold)
    assert np.all(area(tight)<=area(base)+1e-6)
    return tight,wide

def choose():
    assert not (OUT/'choice.json').exists()
    x,ids,_,y,ok,hard=dev('val')
    o=infer(x)
    rank=choose_rank(o,ids,y,ok)
    q=centers(o,ids,rank)
    cutoff=float(confidence(o,q).quantile(.175))
    base=reference(x,ids)
    y=y.numpy()
    print('reference',covered(base,y).mean(),area(base).mean(),flush=True)
    trials=[]
    for mix,temp in [(0.,1.),(.5,1.),(1.,1.),(1.,1.35),(.5,1.35)]:
        p=posterior(x,o,mix,temp)
        tight=select(bank(p,q,area(base)))
        b=bank(p,q,None,True)
        for threshold in (.72,.78,.82,.86,.90,.92,.94,.96,.98,.995):
            wide=select(b,threshold)
            hit=covered(wide,y).mean()
            trials.append(dict(cfg=[mix,temp,threshold],hit=hit,area=area(wide).mean(),
                               tight=covered(tight,y).mean(),small=area(tight).mean()))
    winner=max(trials,key=lambda r:(min(.9,r['hit']),r['tight']-.001*r['area'],-r['area']))
    print('selected',winner,'confidence cutoff',cutoff,flush=True)
    save('choice.json',dict(rank=rank,cutoff=cutoff,funnel=winner['cfg'],trials=trials))
if __name__=='__main__':
    torch.set_num_threads(3);choose()
