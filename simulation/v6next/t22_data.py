"""Matched distances at the final stop. Identical walks across three routes."""
import sys, subprocess, time, hashlib
from multiprocessing import Pool
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import t12_data as d
from t12_data import w,m
OUT=d.OUT.parent/'transfer_22'
BASE=d.BASE.parent/'transfer_22'
d.BASE=d.d.BASE=BASE
d.d.AREA=w.sim.AREA_DIR=BASE/'areas'
routes=('bend','stay')
norm=lambda a:np.linalg.norm(a,axis=-1)

def matched(paths,end,tx):
    a=paths[:,-1]-end
    b=paths[:,-1]-tx
    return ((a[::2]*a[1::2]).sum(1)<=0)&(abs(np.diff(norm(a))[::2])<=.5)&(abs(np.diff(norm(b))[::2])<=.5)

def aligned(q,end,tx):
    a=q[:,-50:]-end
    b=q[:,-50:]-tx
    def gap(v):return abs(norm(v[::2])-norm(v[1::2]))
    return ((a[::2]*a[1::2]).sum(-1)<=0)&(gap(a)<=.5)&(gap(b)<=.5)

def walks(win,clear,end,tx,pos,loc,stops,rng):
    # Build a hidden mask shared across both moving routes.
    check=np.vstack([np.linspace(a,b,11) for a,b in [(stops[0],stops[1]),(stops[1],end)]])
    sel=d.hidden(win,check,pos,.47)
    pts=pos[sel]
    if len(pts)<200:return
    mask=np.zeros_like(clear,bool)
    mask[tuple(loc[sel].T)]=True
    # Limit candidate count for densely occupied distance bins.
    sample=rng.permutation(pts)[:1600]
    v=sample-end
    ids=cKDTree(np.c_[norm(v),norm(sample-tx)]).query_pairs(.4999,p=np.inf,output_type='ndarray')
    a,b=ids.T
    ids=ids[(v[a]*v[b]).sum(1)<0]
    paths=[]
    for i,j in rng.permutation(ids)[:100]:
        if paths and norm(sample[[i,j],None]-np.array([p[-1] for p in paths])).min()<.55:continue
        pair=[]
        for k in rng.permutation([i,j]):
            q=m.walk_long(mask,win,rng,sample[[k]],21)
            if q is None:break
            pair.append(q[:2025][::-1])
        if len(pair)==2 and aligned(np.stack(pair),end,tx).all():paths.extend(pair)
        if len(paths)==8:return np.stack(paths)

def candidate(i):
    row=d.d.plan(i)
    if not row:return
    name=row['name']
    z=np.load(BASE/f'{name}.npz')
    end=z['s'];clear=z['clear']
    win=w.sim.load_window(name,z['box'])
    rng=np.random.default_rng(i+22200)
    loc=np.argwhere(clear>.45)
    pos=win.origin+(loc[:,::-1]+.5)*win.res
    ok=norm(pos-end)<6.25
    for angle in rng.permutation(8)*np.pi/4:
        u=np.array([np.cos(angle),np.sin(angle)])
        for sign in rng.permutation([-1,1]):
            v=sign*np.array([-u[1],u[0]])
            p=np.stack([end-u-v,end-v,end])
            motion=np.vstack([m.leg(a,b,.005) for a,b in [(p[0],p[1]),(p[1],end)]])
            if not m.ok_pts(win,clear,motion,.34).all():continue
            for tx in rng.permutation(z['tx']):
                if norm(motion-tx).min()<.5:continue
                paths=walks(win,clear,end,tx,pos[ok],loc[ok],p,rng)
                if paths is None:continue
                assert matched(paths,end,tx).all()
                for route,idx,yaw,turn in zip(routes,([0,1,2],[2,2,2]),(angle,0),(sign,0)):
                    dst=BASE/route
                    poses=p[idx]
                    ranges=np.stack([w.lc.raycast(win,np.r_[s,0.])[0] for s in poses])
                    d.d.save(dst/f'{name}_trip.npz',poses=poses,paths=paths,ranges=ranges,tx=tx,turn=turn,angle=yaw)
                    d.d.save(dst/f'{name}.npz',**dict(z))
                return row

def audit(row):
    name=row['name']
    z=np.load(BASE/f'{name}.npz')
    win=w.sim.load_window(name,z['box'])
    assert d.d.digest(win.occ)==row['window_hash']
    @lru_cache(None)
    def beams(x,y,h):
        return w.lc.raycast(win,np.array([x,y,h]))[0],w.lc.beam_dirs(h)
    ref=None
    for route in routes:
        a=np.load(BASE/route/f'{name}_trip.npz')
        p=a['poses'];q=a['paths'];legs=np.diff(p,axis=0)
        assert aligned(q,p[-1],a['tx']).all()
        assert matched(q,p[-1],a['tx']).all() and np.allclose(p[-1],z['s'])
        assert np.allclose(norm(legs),0 if route=='stay' else 1)
        assert abs(legs[0]@legs[1]-(route=='line'))<1e-6
        if ref is None:
            ref=q,a['tx']
            speed=norm(np.diff(q,axis=1))*100
            assert speed.min()>.549 and speed.max()<.901
            for boxes in w.sim.scene_boxes(win):
                for c,size in boxes:assert not (abs(q-c)<size/2+[.225,.12]).all(-1).any()
        assert np.array_equal(q,ref[0]) and np.array_equal(a['tx'],ref[1])
        for u in np.arange(0,20.25,1/5.5):
            pos=p[0]+legs[0]*np.clip((u-4)/2.5,0,1)+legs[1]*np.clip((u-13.25)/2.5,0,1)
            yaw=float(a['angle'])+float(a['turn'])*np.pi/2*np.clip((u-11)/2.25,0,1)
            ranges,dirs=beams(*pos,yaw)
            delta=q[:,int(u*100)]-pos
            proj=delta@dirs.T
            dist=np.clip(proj,.12,ranges)
            assert ((delta**2).sum(1)[:,None]-2*proj*dist+dist**2>=.36**2).all()
    return True

def prepare(part):
    if part=='test':
        for path,digest in w.read(OUT/'lock.json').items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    seen=set()
    for i in (9,10,11,12,14,15,16,17,18,19,20,21,22):
        for k in ('train','val','test','map','matched'):
            path=OUT.parent/f'transfer_{i:02}'/(k+'.json')
            if path.exists() and path!=OUT/(part+'.json'):
                for r in w.read(path):seen.update([r['seed'],r['digest'],r['window_hash']])
    start,n={'val':(17501,4),'test':(18501,32)}[part]
    path=OUT/(part+'.json')
    if not path.exists():
        rows=[]
        with Pool(5) as pool:
            for r in pool.imap(candidate,range(start,start+950)):
                if not r:continue
                ids=[r['seed'],r['digest'],r['window_hash']]
                if seen.intersection(ids):continue
                seen.update(ids);rows.append(r)
                print(len(rows),r['name'],flush=True)
                if len(rows)==n:break
        assert len(rows)==n
        w.save(path,rows)
    rows=w.read(path)
    with Pool(4) as pool:assert all(pool.map(audit,rows))
    w.save(OUT/f'audit_{part}.json',dict(visible=0,intersections=0,rooms=len(rows),routes=routes))

SCHEDULE=(50,)*7+(10,)*4+(9,1)
assert sum(SCHEDULE)==400
def render(r):
    import robot_rx_interactive as live
    import t8p2_render as h
    name=r['name']
    a=np.load(BASE/'bend'/f'{name}_trip.npz')
    z=np.load(BASE/f'{name}.npz')
    if all((BASE/k/f'{name}_radio.npz').exists() for k in routes):return
    p=a['poses']
    positions=np.stack([*p,p[2],p[2]])
    offsets=[0,1,2,0,1]
    pairs=dict(bend=[0,1,2],stay=[3,4,2])
    for k,idx in pairs.items():
        with np.load(BASE/k/f'{name}_trip.npz') as saved:
            assert np.array_equal(positions[idx],saved['poses'])
            assert np.array_equal(saved['paths'],a['paths'])
    jobs=[(xy,int(j*2025+d.START[k]),len(SCHEDULE),f'{s}_{j}') for s,(xy,k) in enumerate(zip(positions,offsets)) for j in range(8)]
    class AuditDriver(h.Driver):
        def send(self,msg):
            if msg[0]=='seg':
                n=len(self.segs)
                assert msg[3]==self.cur[1]+sum(SCHEDULE[:n])
                assert msg[2].shape==(SCHEDULE[n],52)
                if n==len(SCHEDULE)-1:assert msg[3]==self.cur[1]+399
            super().send(msg)
    driver=AuditDriver(jobs)
    np.random.default_rng=h.ZeroNoise
    try:live.csi_worker(driver,name,z['box'],[*a['tx'],w.sim.TX_HEIGHT],200000,5,[a['paths'].reshape(-1,2)]*4,packet_schedule=SCHEDULE)
    finally:np.random.default_rng=h._real
    clean,empty=[np.stack([v[j[-1]] for j in jobs]).reshape(5,8,*v[jobs[0][-1]].shape) for v in (driver.out,driver.empty)]
    assert clean.shape==(5,8,400,52) and np.isfinite(clean).all() and (empty.mean(-1)>0).all()
    for k,idx in pairs.items():
        d.d.save(BASE/k/f'{name}_radio.npz',clean=clean[idx],empty=empty[idx],positions=positions[idx],anchors=np.cumsum(SCHEDULE)-SCHEDULE)

def lane(i):subprocess.run([sys.executable,'-B',__file__,sys.argv[1],str(i)],check=True)
if __name__=='__main__':
    for folder in [d.d.AREA,*[BASE/k for k in routes]]:folder.mkdir(parents=True,exist_ok=True)
    part=sys.argv[1]
    if len(sys.argv)==3:
        for row in w.read(OUT/(part+'.json'))[int(sys.argv[2])::4]:
            tic=time.time();render(row)
            print(row['name'],round(time.time()-tic,1),flush=True)
    else:
        prepare(part)
        with ThreadPoolExecutor(4) as pool:list(pool.map(lane,range(4)))
