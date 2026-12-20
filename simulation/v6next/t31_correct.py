"""Joint correction for a fixed common horizon with and without a fourth listen."""
from t31_risk import *
from models.funnel_revisit import Revisit
from models.dual_funnel import display_heat
from t26_sectors import options,arc_sums
from t26_fit import objective,target
from t28_policy import one
from t30_policy import reorder

def subset(pre,ix):
    return {k:x[ix] for k,x in pre.items()}

def tensors(pre,post=None):
    a=polar_features(pre['x'])
    if post is None:
        b=a
    else:
        b=polar_features(torch.cat([post,pre['x'][:,42:44]],1))
    prior=(np.log(pre['p'].clip(1.e-10))+7)/4
    mask=mass_mask(pre['fs'])
    info=torch.tensor(np.stack([prior,mask,np.full_like(prior,float(post is not None))],1)).float()
    return a,b,info

def train_model(before,after,truth,tr,seed,steps):
    torch.manual_seed(seed)
    net=Revisit(before[0].shape[1])
    opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.04)
    hot=target(torch.tensor(truth['end']).float())
    for step in range(steps):
        i=tr[torch.randint(len(tr),(16,))]
        reps=[torch.cat([x[i],y[i]]) for x,y in zip(before,after)]
        h=hot[i].repeat(2,1,1)
        if torch.rand(())<.5:
            reps=[x.flip(-1) for x in reps];h=h.flip(-1)
        z=net(*reps)
        loss=objective(z,h).mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
    return net.eval().state_dict()

@torch.no_grad()
def posterior(states,features):
    results=[]
    for st in states:
        net=Revisit(features[0].shape[1])
        net.load_state_dict(st);net.eval()
        z=(net(*features)+net(*[v.flip(-1) for v in features]).flip(-1))*.5
        results.append(z.flatten(1).softmax(1).view_as(z))
    return torch.stack(results).mean(0).double().numpy()

def fit(group):
    pre=dev_cache('train','pre')
    post=dev_cache('train','post')
    truth=dev_cache('train','labels')
    a,b=tensors(pre),tensors(pre,post)
    if group=='full':
        assert not (OUT/'correct.pt').exists()
        states=[]
        for k,steps in enumerate((150,225,300,375)):
            states.append(train_model(a,b,truth,torch.arange(len(post)),3190+k,steps))
            print('full',k,steps,flush=True)
        torch.save(states,OUT/'correct.pt')
    else:
        for k in range(4):
            path=OUT/f'cross{k}.npz'
            if path.exists():continue
            tr,va=fold(k)
            states=[train_model(a,b,truth,torch.tensor(tr),3200+4*k+j,steps) for j,steps in enumerate((175,300))]
            forecasts=[posterior(states,[v[va] for v in branch]) for branch in (a,b)]
            np.savez_compressed(path,index=va,skip=forecasts[0],listen=forecasts[1])
            print('cross',k,len(va),flush=True)

def cross():
    with_data=[]
    for i in range(4):
        with np.load(OUT/f'cross{i}.npz') as pack:with_data.append(dict(pack))
    ix=np.concatenate([a['index'] for a in with_data])
    assert np.array_equal(np.sort(ix),np.arange(len(ix)))
    return tuple(np.concatenate([a[k] for a in with_data])[ix.argsort()] for k in ('skip','listen'))

def proposed(pre,prob):
    """A best unrestricted sector, a best incumbent-containing sector, and the original."""
    assert np.isfinite(prob).all() and np.allclose(prob.sum((1,2)),1.)
    ids,fs=pre['ids'],pre['fs']
    point=XY[ids[:,0]].astype(float)
    bank=[];heat=[]
    for p,b,pt in zip(prob,area(fs),point):
        arcs=arc_sums(p)
        v,f=options(arcs,b)
        bank.append([one(arcs,b,pt)[1],f[v.argmax()]])
        heat.append(display_heat(p))
    anchored,free=np.stack(bank).transpose(1,0,2)
    i=np.arange(len(ids))
    safe=pre['x'][:,43].numpy()
    cover=tf.stack()['dec'].cover(torch.tensor(np.stack(heat)).float()).detach().numpy()
    # Keep point one whenever possible. Otherwise choose an admissible center
    # using learned two-meter coverage and clearance scores.
    first=ids[:,0].copy()
    for j in np.flatnonzero(~inside(free,point)):
        mask=covered(np.tile(free[j],(len(XY),1)),XY.astype(float))
        allowed=np.flatnonzero(mask)
        allowed=allowed[inside(np.tile(free[j],(len(allowed),1)),XY[allowed].astype(float))]
        if len(allowed)==0:
            free[j]=anchored[j]
            continue
        score=cover[j]*safe[j].clip(.01)**.65
        first[j]=allowed[score[allowed].argmax()]
    proposals=np.stack([fs,anchored,free],1)
    mass=np.stack([(prob*mass_mask(q)).sum((1,2)) for q in [fs,anchored,free]],1)
    q=reorder(ids,first)
    assert inside(free,XY[first].astype(float)).all()
    assert inside(anchored,point).all()
    assert np.allclose(area(free),area(fs),atol=1e-8)
    quality=np.stack([safe[i,first]-safe[i,ids[:,0]],cover[i,first]-cover[i,ids[:,0]]],1)
    return dict(sectors=proposals,mass=mass,ids=np.stack([ids,ids,q],1),quality=quality)

def decide(proposals,miss_probability,cfg):
    switch,minimum,penalty=cfg
    gain=proposals['mass']-proposals['mass'][:,:1]
    # Replacement can cost first-point quality. Penalize an expected loss.
    score=gain.copy()
    score[:,2]+=penalty*np.minimum(0,proposals['quality']).sum(1)
    score[:,2]-=switch
    score[:,0]=minimum*(1.5-miss_probability)
    choice=score.argmax(1)
    i=np.arange(len(choice))
    return dict(fs=proposals['sectors'][i,choice],ids=proposals['ids'][i,choice],choice=choice)

if __name__=='__main__':
    torch.set_num_threads(3)
    fit(sys.argv[1])
