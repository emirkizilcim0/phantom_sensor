"""T23 timing and walker generator, with size-stratified T9 procedural windows."""
import sys,time,subprocess,hashlib
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from t24_views import g,w,m,OUT,BASE
from t9_data import save,digest

AREA=BASE/'areas'
SIZES=(8.5,10.,11.5)
def width(i):return SIZES[i%3]

# Adapted from t9_data.plan. Keep historical eligibility checks at the new width.
def plan(i):
    seed=619400+i
    name=f'W9_{i}'
    dst=BASE/(name+'.npz')
    if dst.exists():
        with np.load(dst) as a:
            return dict(name=name,seed=seed,digest=str(a['digest']),window_hash=str(a['window_hash']))
    maps,_=w.pb.build(seed,v2=i%4==0)
    save(AREA/(name+'.npz'),**maps)
    rng=np.random.default_rng(seed+140)
    low=maps['origin']
    high=low+maps['res']*np.array(maps['floor'].shape[::-1])
    size=width(i)
    if size>(high-low).min()-.2:return
    for attempt in range(12):
        xy=rng.uniform(low,high-size)
        box=[*xy,*(xy+size)]
        win=w.sim.load_window(name,box)
        clear=m.clear_of(win)
        loc=np.argwhere(clear>.43)
        if len(loc)<600:continue
        pos=win.origin+(loc[:,::-1]+.5)*win.res
        s=pos[rng.integers(len(pos))]
        ranges=w.lc.raycast(win,np.r_[s,0.])[0]
        if (ranges>2).mean()<.2:continue
        dist=np.linalg.norm(pos-s,axis=1)
        txc=pos[(dist>1)&(dist<4)]
        if len(txc)<2:continue
        a=txc[rng.integers(len(txc))]
        txc=txc[np.linalg.norm(txc-a,axis=1)>1.5]
        if not len(txc):continue
        tx=np.stack([a,txc[rng.integers(len(txc))]])
        ok=(dist>1.2)&(dist<6.3)
        # Conservative angular test at cell centres. Recheck continuous paths below.
        p=pos[ok]-s
        dirs=w.lc.beam_dirs(0.)
        phi=np.arctan2(dirs[:,1],dirs[:,0])
        order=phi.argsort()
        mid=np.searchsorted(phi[order],np.arctan2(p[:,1],p[:,0]))
        jj=order[(mid[:,None]+np.arange(-26,26))%360]
        t=(p[:,None]*dirs[jj]).sum(2)
        disc=.43**2-(p*p).sum(1)[:,None]+t*t
        hidden=~((disc>0)&(t-np.sqrt(disc.clip(0))<ranges[jj])).any(1)
        starts=pos[ok][hidden]
        if len(starts)<650:continue
        mask=np.zeros_like(clear,bool)
        mask[tuple(loc[ok][hidden].T)]=True
        paths=[]
        for _ in range(120):
            q=m.walk_long(mask,win,rng,starts,nseg=6)
            if q is None:break
            q=q[-400:]
            if any(np.linalg.norm(u[-1]-q[-1])<1. for u in paths):continue
            if not m.hidden(win,[s],q,.36).all():continue
            paths.append(q)
            if len(paths)==10:break
        if len(paths)!=10:continue
        d,wh=digest(maps['occ']),digest(win.occ)
        save(dst,s=s,tx=tx,box=box,paths=paths,ranges=ranges,digest=d,window_hash=wh,
             floor=win.floor,clear=clear,origin=win.origin,res=win.res,
             samples=starts[rng.choice(len(starts),384,replace=False)]-s)
        return dict(name=name,seed=seed,digest=d,window_hash=wh)
    return None


g.BASE=g.d.BASE=g.d.d.BASE=BASE
g.OUT=OUT
g.d.d.AREA=w.sim.AREA_DIR=AREA
g.d.d.plan=plan

def check():
    for path,expected in w.read(OUT/'lock.json').items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==expected,path

def prepare(part):
    check()
    path=OUT/(part+'.json')
    seen=g.seen_ids()
    for k in ('test','matched'):
        other=OUT/(k+'.json')
        if other.exists() and other!=path:
            for r in w.read(other):seen.update([r['seed'],r['digest'],r['window_hash']])
    start,n,kind={'test':(25001,48,'ordinary'),'matched':(26501,24,'matched')}[part]
    if not path.exists():
        rows=[];need={size:n//3 for size in SIZES}
        with Pool(6) as pool:
            for r in pool.imap(g.candidate,[(i,kind) for i in range(start,start+1200)]):
                if not r:continue
                size=width(int(r['name'].split('_')[-1]))
                keys=[r['seed'],r['digest'],r['window_hash']]
                if not need[size] or seen.intersection(keys):continue
                need[size]-=1
                rows.append(dict(r,size=size));seen.update(keys)
                if len(rows)%4==0:print(part,len(rows),need,flush=True)
                if len(rows)==n:break
        assert len(rows)==n
        w.save(path,rows)
    rows=w.read(path)
    assert len(rows)==n
    with Pool(5) as pool:stats=pool.map(g.audit,rows)
    for r in rows:
        with np.load(BASE/(r['name']+'.npz')) as z:
            assert np.allclose(np.array(z['clear'].shape)*z['res'],r['size'])
    w.save(OUT/('audit_'+part+'.json'),dict(buildings=len(stats),walks=8*n,visible=0,intersections=0))

def lane(i):
    subprocess.run([sys.executable,'-B',__file__,sys.argv[1],str(i)],check=True)

def validate(row):
    name=row['name']
    with np.load(BASE/(name+'_radio.npz')) as x,np.load(BASE/(name+'_trip.npz')) as a:
        assert np.array_equal(a['poses'],x['positions'])
        assert np.array_equal(x['anchors'],np.cumsum(g.SCHEDULE)-g.SCHEDULE)
        assert np.array_equal(x['last'],np.array([399,1099,2024])[:,None]+np.arange(8)*2025)
        assert x['clean'].shape==(3,8,400,52) and np.isfinite(x['clean']).all()

if __name__=='__main__':
    AREA.mkdir(exist_ok=True)
    part=sys.argv[1]
    if len(sys.argv)==3:
        check()
        for r in w.read(OUT/(part+'.json'))[int(sys.argv[2])::4]:
            tic=time.time()
            g.render(r,jobs=g.JOBS[:3])
            validate(r)
            print(part,r['name'],round(time.time()-tic,1),flush=True)
    else:
        prepare(part)
        with ThreadPoolExecutor(4) as pool:list(pool.map(lane,range(4)))
