"""Decode the learned distribution into disjoint sectors with a fixed summed area."""
from t26_fit import *
from t25_policy import reference,area,covered,polar,XY,diff
from functools import lru_cache
STEP=360/A
WIDTH=np.arange(30,151,15)
START=np.arange(A)
ANGLE=np.deg2rad(START[None,:]*STEP+WIDTH[:,None]/2)
NEAR=np.arange(0,6.76,.25)
SPLITS=np.array([.30,.40,.50,.60,.70,.80])
GAP=10
@lru_cache(None)
def compat():
    center=ANGLE.flatten();w=np.repeat(WIDTH,A)
    return diff(center[:,None],center)>=np.deg2rad((w[:,None]+w)/2+GAP)-1e-12

def weights(low,high):
    # Uniform density within each polar cell for partial boundary cells.
    r=np.arange(R)*.5
    return ((np.minimum((r+.5)**2,high[...,None]**2)-np.maximum(r**2,low[...,None]**2)).clip(min=0)/(r+.25))

def arc_sums(p):
    cumulative=np.pad(np.tile(p,(1,2)).cumsum(1),((0,0),(1,0)))
    return cumulative[:,START[None]+(WIDTH/STEP).astype(int)[:,None]].transpose(1,2,0)-cumulative[:,START].T[None,:,:]

def options(arcs,budget,center=None):
    lo=np.broadcast_to(NEAR,(len(WIDTH),len(NEAR)))
    size=2*budget/np.deg2rad(WIDTH[:,None])
    if center is not None:
        theta,r=center
        lo=lo.clip(np.sqrt(np.maximum(0,r*r-size)),r)
    hi=np.sqrt(lo**2+size)
    mass=arcs@weights(lo,hi).transpose(0,2,1)
    best=mass.argmax(2)
    j=np.arange(len(WIDTH))[:,None]
    val=mass[j,START,best]
    if center is not None:
        val=np.where(diff(ANGLE,theta)<=np.deg2rad(WIDTH[:,None]/2)+1.e-12,val,-np.inf)
    f=np.stack([ANGLE,np.broadcast_to(WIDTH[:,None],ANGLE.shape),lo[j,best],hi[j,best]],2)
    return val.ravel(),f.reshape(-1,4)

def decode(p,budget,first):
    center=polar(first.astype(float))
    arcs=arc_sums(p)
    v,f=options(arcs,budget,center)
    one=f[v.argmax()]
    candidates=[]
    for fraction in SPLITS:
        u,a=options(arcs,budget*fraction,center)
        v,b=options(arcs,budget*(1-fraction))
        i=np.flatnonzero(np.isfinite(u))
        z=np.where(compat()[i],u[i,None]+v,-np.inf)
        j,k=np.unravel_index(z.argmax(),z.shape)
        assert np.isfinite(z[j,k])
        candidates.append((z[j,k],a[i[j]],b[k]))
    _,left,right=max(candidates,key=lambda row:row[0])
    low=NEAR
    high=np.sqrt(low**2+budget/np.pi)
    k=(weights(low,high)@p.sum(1)).argmax()
    return np.stack([one,left,right,[0.,360.,low[k],high[k]]])

def verify(ids,base,out):
    first=XY[ids[:,0].numpy()].astype(float)
    one,left,right,ring=out.transpose(1,0,2)
    assert np.isfinite(out).all() and (out[:,:,2]>=0).all() and (out[:,:,3]>out[:,:,2]).all()
    for f in (one,left):
        a,r=polar(first)
        assert (diff(f[:,0],a)<=np.deg2rad(f[:,1]/2)+1e-11).all()
        assert (r>=f[:,2]-1e-11).all() and (r<=f[:,3]+1e-11).all()
    assert np.all(diff(left[:,0],right[:,0])>=np.deg2rad((left[:,1]+right[:,1])/2+GAP)-1e-11)
    for a in (area(one),area(left)+area(right),area(ring)):
        assert np.allclose(a,area(base),rtol=0,atol=1e-9)

def funnels(p,x,ids):
    assert np.allclose(p.sum((1,2)),1) and (p>=0).all()
    base=reference(x,ids)
    out=np.stack([decode(prob,a,XY[i]) for prob,a,i in zip(p,area(base),ids[:,0].numpy())])
    verify(ids,base,out)
    return dict(base=base,single=out[:,0],primary=out[:,1],secondary=out[:,2],ring=out[:,3])

def check():
    rng=np.random.default_rng(26)
    assert np.allclose(compat(),compat().T)
    assert np.allclose(arc_sums(np.full((R,A),1/(A*R))).sum(2),WIDTH[:,None]/360)
    p=np.zeros((R,A));p[6,0]=.55;p[6,36]=.45
    a=decode(p,18.,np.array([3.,0.]))
    assert all(covered(a[j:j+1],np.array([[r,.01]]))[0] for j,r in [(1,3.1),(2,-3.1)])
    ids=torch.tensor(rng.integers(0,576,(30,3)))
    base=np.array([[0.,90.,0.,v] for v in rng.uniform(.5,9,len(ids))])
    verify(ids,base,np.stack([decode(rng.random((R,A)),b,XY[i]) for b,i in zip(area(base),ids[:,0].numpy())]))
    print('decoder checks passed',flush=True)

if __name__=='__main__':check()
