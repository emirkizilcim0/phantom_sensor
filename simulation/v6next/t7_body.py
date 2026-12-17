"""Dynamic tissue surrogate. Use offline simulation only. Single torso reference for all six parts."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
from t7_paths import *
import h4po_dataset as d
import body_hybrid_po as h

def synth(z,meta,j,step,rows,rigid=False):
    """Accumulate complex fields, then detect magnitude only after coherent summation."""
    rng=np.random.default_rng(meta['seed']*17+j)
    parts=h.body_model('parts',height=rng.uniform(1.57,1.85),width=rng.uniform(.91,1.07))
    xyz=z['walk'][j,400:801]
    dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
    gait=2*np.pi*dist/rng.uniform(1.05,1.38)+rng.uniform(0,2*np.pi)
    breath=.004*np.sin(2*np.pi*rng.uniform(.18,.35)*np.arange(401)/100+rng.uniform(0,6.28))
    turn=rng.normal(0,.12)
    body=np.zeros((400,52),complex)
    weights=np.zeros(400)
    for n,anchor in enumerate(range(0,401,step)):
        ix=np.arange(max(0,anchor-step+1),min(400,anchor+step))
        taper=.5+.5*np.cos(np.pi*(ix-anchor)/step)
        weights[ix]+=taper
        a,b=(v[v[:,2]>0] for v in rows[n])
        if not len(a) or not len(b):continue
        heading=xyz[min(400,anchor+12)]-xyz[max(0,anchor-12)]
        yaw=np.arctan2(heading[1],heading[0])-np.pi/2+turn
        forward=np.array([-np.sin(yaw),np.cos(yaw),0.])
        ref=np.r_[xyz[anchor],1.10]
        ki,kj=a[:,3:],-b[:,3:]
        base=np.c_[xyz[ix]-xyz[anchor],np.zeros(len(ix))]
        ci,cj=d.coef(a),d.coef(b)
        for k,part in enumerate(parts):
            # Approximate small limb translations along travel. Contralateral gait.
            delta=base.copy()
            if not rigid:
                swing=(0,0,.085,-.085,-.095,.095)[k]
                delta+=(swing*np.sin(gait[ix])+(breath[ix] if k==0 else 0))[:,None]*forward
                delta[:,2]+=.012*np.cos(2*gait[ix])
                if k in (2,3):delta[:,2]+=.025*np.maximum(0,(-1)**k*np.cos(gait[ix]))
            sc=h.scatter_matrix([part],ki,kj,ref,yaw,a[:,2]*d.C0,b[:,2]*d.C0)
            left=np.exp(-1j*h.K*(delta@ki.T))
            right=np.exp(1j*h.K*(delta@kj.T))
            field=np.einsum('ij,tj,jf->tif',sc,right,cj,optimize=True)
            body[ix]+=taper[:,None]*np.einsum('ti,if,tif->tf',left,ci,field,optimize=True)
    assert np.max(abs(weights-1))<1.e-8 and np.isfinite(body).all()
    return body

def room(meta,step=50,seed=1,rigid=False):
    name=meta['name']
    f=cache(name,step,seed)
    dst=BASE/f'field_{name}_r{RAYS}_{step}_{seed}_{int(rigid)}.npz'
    if dst.exists():return
    with np.load(f) as q:
        rows=q['rows'].reshape(6,-1,2,12,6)
        static=q['static']
        assert q['digest']==meta['digest']
        with np.load(ROOT/meta['source']/(name+'.npz')) as z:
            assert np.allclose(q['pts'][:,:2],z['walk'][:6,400:801:step].reshape(-1,2))
            x=np.stack([synth(z,meta,j,step,rows[j],rigid) for j in range(6)])
    with dst.open('xb') as fp:
        np.savez_compressed(fp,field=x.astype('complex64'),background=static[0])
if __name__=='__main__':
    t=time.time()
    for meta in init():
        path=cache(meta['name'],50,1)
        limit=time.time()+90
        while not path.exists() and time.time()<limit:time.sleep(1.)
        if not path.exists():break
        time.sleep(.08)
        room(meta)
        print(meta['name'],round(time.time()-t,1),flush=True)
