"""Transfer 09. Fresh procedural walk splits, one real Pygame worker per transmission."""
import os, sys, time, hashlib, json
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import t8p2_missions as m
import t6_walk as w

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'slam_out/v6_next/transfer_09'
BASE=Path('D:/kiroshi_cache/v6_next/transfer_09')
AREA=BASE/'areas'
PART={'train':(4001,4200,24),'val':(4301,4351,8),'test':(4501,4600,24),'map':(4701,5000,160)}
w.sim.AREA_DIR=AREA

def digest(x):
    return min(hashlib.sha256(np.ascontiguousarray(np.rot90(y,i)).tobytes()).hexdigest()
               for y in (x,x[:,::-1]) for i in range(4))

def save(path,**kw):
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**kw)
    tmp.replace(path)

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
    size=min(10.,(high-low).min()-.2)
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

def make(part):
    if part=='test':assert (OUT/'lock.json').is_file()
    AREA.mkdir(exist_ok=True,parents=True)
    fn=OUT/(part+'.json')
    if fn.exists():return
    start,stop,n=PART[part]
    seen={v['digest'] for v in w.read(w.OUT/'rooms.json')}
    for key in PART:
        f=OUT/(key+'.json')
        if f.exists():
            for v in w.read(f):seen.update((v['digest'],v['window_hash']))
    rows=[]
    with Pool(4) as pool:
        for row in pool.imap(plan,range(start,stop)):
            if row is None or row['digest'] in seen or row['window_hash'] in seen:continue
            seen.update((row['digest'],row['window_hash']))
            rows.append(row)
            if len(rows)%8==0:print(part,len(rows),row['name'],flush=True)
            if len(rows)==n:break
    assert len(rows)==n
    w.save(fn,rows)

def render(name):
    import t8p2_render as r
    import robot_rx_interactive as live
    assert live.sim.AREA_DIR==AREA
    z=np.load(BASE/(name+'.npz'))
    walk=z['paths'].reshape(-1,2)
    for k,tx in enumerate(z['tx']):
        dst=BASE/f'{name}_tx{k}.npz'
        if dst.exists():continue
        drv=r.Driver([(z['s'],j*400,8,str(j)) for j in range(10)])
        np.random.default_rng=r.ZeroNoise
        try:
            live.csi_worker(drv,name,z['box'],[*tx,w.sim.TX_HEIGHT],200000,5,[walk]*4)
        finally:
            np.random.default_rng=r._real
        data=np.stack([drv.out[str(j)] for j in range(10)])
        background=np.stack([drv.empty[str(j)] for j in range(10)])
        assert data.shape==(10,400,52) and np.isfinite(data).all() and np.all(background.mean(1)>0)
        assert np.allclose(background,background[0],atol=1e-10)
        save(dst,clean=data,empty=background,tx=tx,digest=z['digest'])

def radio(part,lane=0,count=1,reverse=False):
    if part=='test':assert (OUT/'lock.json').is_file()
    rows=w.read(OUT/(part+'.json'))
    for row in (rows[::-1] if reverse else rows)[lane::count]:
        name=row['name']
        if all((BASE/f'{name}_tx{k}.npz').exists() for k in range(2)):continue
        if reverse:
            # The original ascending process owns the first remaining rooms.
            if sum(not (BASE/f"{v['name']}_tx1.npz").exists() for v in rows[:rows.index(row)])<4:break
        t=time.time()
        try:render(name)
        finally:
            dt=time.time()-t
            with (OUT/'times.jsonl').open('a') as f:
                f.write(json.dumps(dict(part=part,room=name,seconds=round(dt,2)))+'\n')
        print(part,name,round(dt,1),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='parallel':
        import subprocess
        from concurrent.futures import ThreadPoolExecutor
        count=int(sys.argv[3])
        def one(i):
            subprocess.run([sys.executable,'-B',__file__,'lane',sys.argv[2],str(i),str(count)],check=True)
        with ThreadPoolExecutor(count) as pool:
            list(pool.map(one,range(count)))
        sys.exit()
    if sys.argv[1]=='lane':
        radio(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),'reverse' in sys.argv)
        sys.exit()
    for part in sys.argv[2:]:
        if sys.argv[1]=='plan':make(part)
        elif sys.argv[1]=='render':radio(part)
        else:raise ValueError(sys.argv[1])
