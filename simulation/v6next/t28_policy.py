"""Joint scoring of a valid first recommendation and its continuous sector."""
from t28_fit import *
from t25_eval import stats,metrics
from models.dual_funnel import diff

def one(arcs,budget,point):
    a,r=polar(point.astype(float))
    score,bank=options(arcs,budget,(a,r))
    best=score.argmax()
    f=bank[best].copy()
    # Tiny inward adjustment when a grid center lies on an exact angular/range edge.
    if diff(f[0],a)>=np.deg2rad(f[1]/2)-1e-9:
        f[0]+=np.sign(np.sin(a-f[0]))*1e-9
    sq=2*budget/np.deg2rad(f[1])
    f[2]=np.clip(f[2],np.sqrt(max(0.,(r+1.e-8)**2-sq)),r-1.e-8)
    f[3]=np.sqrt(f[2]**2+sq)
    return score[best],f

def choices(z,p,ids,budget):
    pos,safe,hit,near,far,err=z
    coverage=t.ts.load_decoder().cover(pos.softmax(1)).clamp_min(1e-8)
    utility=.35*coverage.log()+hit.sigmoid()+.3*near.sigmoid()-1.6*far.sigmoid()-.5*err
    # Pool an unrestricted optimum and local corrections around the old first center.
    shift=(G[None]-G[ids[:,0],None]).norm(dim=2)
    # Alternatives stay fixed and the same grid point may not be selected twice.
    ban=torch.zeros_like(utility,dtype=torch.bool).scatter_(1,ids[:,1:],True)
    candidates=[ids[:,0]]
    for limit in (.61,1.35,2.45,20.):
        for weight in (.4,1.6,4.):
            value=utility+weight*F.logsigmoid(safe)
            candidates.append(value.masked_fill(ban|(shift>limit),-torch.inf).argmax(1))
    c=torch.stack(candidates,1)
    a=np.empty((len(p),c.shape[1],4))
    mass=np.empty(c.shape)
    for i,prob in enumerate(p):
        arcs=arc_sums(prob)
        found={}
        for j,k in enumerate(c[i].tolist()):
            if k not in found:found[k]=one(arcs,budget[i],XY[k])
            mass[i,j],a[i,j]=found[k]
    return (c,utility.gather(1,c),safe.gather(1,c),shift.gather(1,c),torch.tensor(mass),a)

def decide(params,batch,ids):
    clearance,cost,sector,stick=params
    candidates,value,safe,shift,mass,fs=batch
    score=value+clearance*F.logsigmoid(safe)-cost*shift+sector*mass
    score[:,0]+=stick
    j=score.argmax(1)
    i=torch.arange(len(ids))
    q=ids.clone()
    q[:,0]=candidates[i,j]
    assert (q.sort(1).values.diff(1)>0).all()
    return q,fs[i.numpy(),j.numpy()]

def measure(q,f,y,ok):
    r=stats(metrics(q.numpy(),y,ok))
    r['funnel']=float(covered(f,y).mean())
    d=np.linalg.norm(XY[q[:,0].numpy()]-y,axis=1)
    r['valid_hit']=float(((d<2)&ok[np.arange(len(y)),q[:,0].numpy()]).mean())
    return r

def choose():
    assert not (OUT/'choice.json').exists()
    x,ids,y,ok,hard,p=data('val')
    z,prob=infer(x)
    base=reference(x,ids)
    budget=area(base)
    old=ref.funnels(p,x,ids)['single']
    y=y.double().numpy();ok=ok.numpy()
    baseline=measure(ids,old,y,ok)
    results=[]
    # Validation determines how much of the T26 prior to retain.
    for blend in (0.,.5,1.):
        batch=choices(z,(1-blend)*prob+blend*p,ids,budget)
        for safe in (.3,.8,1.6,3.):
            for cost in (.05,.2,.5):
                for gain in (1.,4.,8.):
                    for stick in (0.,.1,.3,.6):
                        params=[safe,cost,gain,stick]
                        q,f=decide(params,batch,ids)
                        r=measure(q,f,y,ok)
                        if torch.equal(q,ids):continue
                        d=np.array([r[k]-baseline[k] for k in ['valid','valid_hit','first','within1','any3','funnel','over6','median','p90']])*[1,1,1,1,1,1,-1,-1,-1]
                        score=(d+2*np.minimum(d,0))@np.array([3,4,3,1,2,5,4,.35,.35])
                        passed=bool(d[0]>=.03 and np.min(d[[2,4,5,6,7,8]])>=0)
                        results.append((passed,score,[blend]+params,r))
    passed,score,policy,r=max(results,key=lambda v:(v[0],v[1]))
    save('choice.json',dict(policy=policy,validation_eligible=passed,baseline=baseline,chosen=r,trials=len(results)))
    print(passed,policy,baseline,r)
if __name__=='__main__':
    torch.set_num_threads(2);choose()
