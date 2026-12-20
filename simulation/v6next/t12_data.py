"""Scripted L-route and equal-time stationary control with one continuous walker."""
import sys,subprocess,time
from multiprocessing import Pool
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import t9_data as d
from t9_data import w,m
BASE=d.BASE.parent/'transfer_12'
OUT=d.OUT.parent/'transfer_12'
d.BASE,d.OUT,d.AREA=BASE,OUT,BASE/'areas'
w.sim.AREA_DIR=d.AREA
SPLIT={'train':(7101,24),'val':(7301,8),'test':(7601,24)}
START=np.array([0,700,1625])
N=8

def hidden(win,poses,pts,r):
    dirs=w.lc.beam_dirs(0.)
    angles=np.arctan2(dirs[:,1],dirs[:,0]); order=angles.argsort()
    good=np.ones(len(pts),bool)
    for s in poses:
        a=np.where(good)[0]
        delta=pts[a]-s
        ranges=w.lc.raycast(win,np.r_[s,0.])[0]
        mid=np.searchsorted(angles[order],np.arctan2(delta[:,1],delta[:,0]))
        # Exclude nearby points, then only beams intersecting the body can see it.
        jj=order[(mid[:,None]+np.arange(-30,31))%360]
        proj=(delta[:,None]*dirs[jj]).sum(2)
        ds=(delta**2).sum(1)
        disc=r*r-ds[:,None]+proj**2
        good[a]=(ds>1.)&~((disc>0)&(proj>0)&(proj-np.sqrt(disc.clip(0))<ranges[jj])).any(1)
    return good

def plan(i):
    row=d.plan(i)
    if not row:return
    name=row['name']
    dest=BASE/f'{name}_trip.npz'
    if dest.exists():return row
    z=np.load(BASE/(name+'.npz')); end=z['s']
    win=w.sim.load_window(name,z['box']); clear=z['clear']
    rng=np.random.default_rng(i+927)
    loc=np.argwhere(clear>.43)
    pos=win.origin+(loc[:,::-1]+.5)*win.res
    ok=np.linalg.norm(pos-end,axis=1)<6.25
    pos,loc=pos[ok],loc[ok]
    for angle in rng.permutation(8)*np.pi/4:
        u=np.array([np.cos(angle),np.sin(angle)])
        for sign in (1,-1):
            v=sign*np.array([-u[1],u[0]])
            p=np.stack([end-u-v,end-v,end])
            route=np.concatenate([m.leg(a,b,.02) for a,b in zip(p,p[1:])])
            if not m.ok_pts(win,clear,route,.34).all():continue
            tx=z['tx'][i%2]
            if np.linalg.norm(route-tx,axis=1).min()<.5:continue
            poses=np.concatenate([np.linspace(a,b,11) for a,b in zip(p,p[1:])])
            sel=hidden(win,poses,pos,.46)
            if sel.sum()<600:continue
            mask=np.zeros_like(clear,bool);mask[tuple(loc[sel].T)]=True
            paths=[]
            for _ in range(160):
                q=m.walk_long(mask,win,rng,pos[sel],21)
                if q is None:continue
                q=q[:2025]
                if any(np.linalg.norm(q[-1]-a[-1])<.85 for a in paths):continue
                paths.append(q)
                if len(paths)==N:break
            if len(paths)!=N:continue
            ranges=np.stack([w.lc.raycast(win,np.r_[s,0.])[0] for s in p])
            d.save(dest,poses=p,paths=paths,ranges=ranges,tx=tx,turn=sign,angle=angle)
            return row

def make(part):
    if part=='test':assert (OUT/'lock.json').is_file()
    d.AREA.mkdir(exist_ok=True,parents=True)
    path=OUT/f'{part}.json'
    if path.exists():return
    seen=set()
    for i in (9,10,11,12):
        for k in ('train','val','test','map'):
            file=OUT.parent/f'transfer_{i:02}'/f'{k}.json'
            if file.exists():
                for r in w.read(file):seen.update([r['digest'],r['window_hash'],r['seed']])
    start,n=SPLIT[part]
    rows=[]
    with Pool(4) as pool:
        for r in pool.imap(plan,range(start,start+99)):
            if not r:continue
            ids=[r[k] for k in ('digest','window_hash','seed')]
            if seen.intersection(ids):continue
            rows.append(r);seen.update(ids)
            if len(rows)==n:break
    assert len(rows)==n
    w.save(path,rows)
    print(part,len(rows),rows[-1]['name'],flush=True)

def render(r):
    import robot_rx_interactive as live
    import t8p2_render as h
    name=r['name'];dst=BASE/f'{name}_radio.npz'
    if dst.exists():return
    a=np.load(BASE/f'{name}_trip.npz');z=np.load(BASE/f'{name}.npz')
    assert live.sim.AREA_DIR==d.AREA
    jobs=[(a['poses'][s],int(j*2025+START[k]),8,f'{j}_{s}_{k}')
          for s,k in [(0,0),(1,1),(2,2),(2,0),(2,1)] for j in range(N)]
    drv=h.Driver(jobs)
    np.random.default_rng=h.ZeroNoise
    try:live.csi_worker(drv,name,z['box'],[*a['tx'],w.sim.TX_HEIGHT],200000,5,[a['paths'].reshape(-1,2)]*4)
    finally:np.random.default_rng=h._real
    clean,empty=[np.stack([v[j[-1]] for j in jobs]).reshape(5,N,*v[jobs[0][-1]].shape) for v in [drv.out,drv.empty]]
    assert clean.shape==(5,N,400,52) and np.isfinite(clean).all() and (empty.mean(-1)>0).all()
    d.save(dst,clean=clean,empty=empty)

if __name__=='__main__':
    if sys.argv[1]=='lane':
        for part in sys.argv[3:]:
            for r in w.read(OUT/(part+'.json'))[int(sys.argv[2])::4]:
                start=time.time();render(r)
                print(part,r['name'],round(time.time()-start,1),flush=True)
    else:
        for part in sys.argv[1:]:make(part)
        def task(i):subprocess.run([sys.executable,'-B',__file__,'lane',str(i),*sys.argv[1:]],check=True)
        with ThreadPoolExecutor(4) as pool:list(pool.map(task,range(4)))
