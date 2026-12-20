"""Transfer 16: continue each walk for four seconds at the final stop."""
import sys, time, subprocess
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from functools import lru_cache
import numpy as np
import t14_data as g
from t14_data import d
OUT=g.OUT.parent/'transfer_16'
BASE=g.BASE.parent/'transfer_16'
OLD=BASE.parent/'transfer_15'
g.OUT=d.OUT=d.d.OUT=g.audit.OUT=OUT
g.BASE=d.BASE=d.d.BASE=g.audit.BASE=BASE
d.d.AREA=d.w.sim.AREA_DIR=BASE/'areas'
N=d.N
def extend(row,part):
    name=row['name']
    src=BASE if part=='test' else OLD
    d.w.sim.AREA_DIR=src/'areas'
    dst=BASE/(name+'_more.npz')
    if dst.exists():return True
    with np.load(src/(name+'.npz')) as z,np.load(src/(name+'_trip.npz')) as a:
        win=d.w.sim.load_window(name,z['box'])
        end=a['poses'][-1]
        clear=z['clear']
        walls,furniture=d.w.sim.scene_boxes(win)
        mask=clear>.43
        pos=np.argwhere(mask)
        xy=win.origin+(pos[:,::-1]+.5)*win.res
        good=np.linalg.norm(xy-end,axis=1)<6.25
        good[good]=d.hidden(win,[end],xy[good],.46)
        mask[tuple(pos[~good].T)]=False
        rng=np.random.default_rng(row['seed']+16000)
        paths=[]
        for track in a['paths']:
            for trial in range(80):
                p=track[-1]
                direction=np.arctan2(*(track[-1]-track[-2])[::-1])
                chunks=[]
                for _ in range(4):
                    for k in range(40):
                        theta=direction+rng.normal(0,.52) if k<5 else rng.uniform(-np.pi,np.pi)
                        pts=p+np.arange(1,101)[:,None]*np.array([np.cos(theta),np.sin(theta)])*rng.uniform(.0055,.009)
                        i,j=win.to_cell(pts)
                        if i.min()>=0 and j.min()>=0 and i.max()<len(mask) and j.max()<mask.shape[1] and mask[i,j].all():
                            chunks.append(pts);direction=theta;p=pts[-1];break
                    else:break
                if len(chunks)!=4:continue
                q=np.concatenate(chunks)
                if any((np.abs(q-c)<size/2+[.225,.12]).all(1).any() for c,size in walls+furniture):continue
                if not d.hidden(win,[end],q,.36).all():continue
                paths.append(q);break
            else:return False
        paths=np.stack(paths)
        heading=float(a['angle'])+float(a['turn'])*np.pi/2
        ranges=d.w.lc.raycast(win,np.r_[end,heading])[0]
        dirs=d.w.lc.beam_dirs(heading)
        for index in range(400):
            vec=paths[:,index]-end
            proj=vec@dirs.T
            t=np.clip(proj,.12,ranges)
            if ((vec**2).sum(1)[:,None]-2*proj*t+t*t<.36**2).any():return False
        speed=np.linalg.norm(np.diff(np.concatenate([a['paths'][:,-1:],paths],1),axis=1),axis=2)*100
        assert speed.min()>.549 and speed.max()<.901
        d.d.save(dst,paths=paths)
    return True

def candidate(i):
    row=d.plan(i)
    if not row or not extend(row,'test'):return
    # Scheduled visibility along the L route before the extra 4 s.
    with np.load(BASE/(row['name']+'.npz')) as z,np.load(BASE/(row['name']+'_trip.npz')) as a:
        win=d.w.sim.load_window(row['name'],z['box'])
        p=a['poses'];legs=np.diff(p,axis=0)
        q=a['paths']
        @lru_cache(maxsize=128)
        def rays(pose):return d.w.lc.raycast(win,np.asarray(pose))[0]
        for u in np.arange(0,20.25,1/5.5):
            pos=p[0]+legs[0]*np.clip((u-4)/2.5,0,1)+legs[1]*np.clip((u-13.25)/2.5,0,1)
            yaw=float(a['angle'])+float(a['turn'])*np.pi/2*np.clip((u-11)/2.25,0,1)
            for loc,h in [(pos,yaw),(p[-1],0.)]:
                ranges=rays(tuple(np.r_[loc,h]))
                vec=q[:,int(u*100)]-loc
                proj=vec@d.w.lc.beam_dirs(h).T
                t=np.clip(proj,.12,ranges)
                if ((vec**2).sum(1)[:,None]-2*proj*t+t*t<.36**2).any():return
    return row

def prepare(part):
    if (OUT/(part+'.json')).exists():return
    if part=='test':
        assert (OUT/'lock.json').exists()
        seen=set()
        for i in (9,10,11,12,14,15):
            for k in ('train','val','test','map'):
                path=OUT.parent/f'transfer_{i:02}'/(k+'.json')
                if path.exists():
                    for r in d.w.read(path):seen.update([r['seed'],r['digest'],r['window_hash']])
        rows=[]
        with Pool(4) as pool:
            for r in pool.imap(candidate,range(10101,10220)):
                if not r:continue
                ids=[r['seed'],r['digest'],r['window_hash']]
                if seen.intersection(ids):continue
                seen.update(ids);rows.append(r)
                if len(rows)==32:break
        assert len(rows)==32
        d.w.save(OUT/'test.json',rows)
        cast=d.w.lc.raycast
        current=[None]
        @lru_cache(maxsize=128)
        def fixed(pose):return cast(current[0],np.asarray(pose))
        def cached(win,pose):
            if current[0] is not win:
                current[0]=win
                fixed.cache_clear()
            return fixed(tuple(pose))
        d.w.lc.raycast=cached
        try:g.audit.audit('test')
        finally:d.w.lc.raycast=cast
    else:
        rows=d.w.read(OUT.parent/'transfer_15'/(part+'.json'))
        for r in rows:assert extend(r,part),r
        d.w.save(OUT/(part+'.json'),rows)
    print(part,len(rows),'extended',flush=True)

def render(row,part):
    import robot_rx_interactive as live
    import t8p2_render as h
    src=BASE if part=='test' else OLD
    d.w.sim.AREA_DIR=src/'areas'
    name=row['name']
    dst=BASE/(name+'_extra.npz')
    if dst.exists():return
    with np.load(src/(name+'_trip.npz')) as a,np.load(src/(name+'.npz')) as z,np.load(BASE/(name+'_more.npz')) as q:
        paths=q['paths']
        jobs=[(a['poses'][2],j*400,8,str(j)) for j in range(N)]
        if part=='test':
            paths=np.concatenate([a['paths'],paths],axis=1)
            jobs=[(a['poses'][s],int(j*2425+d.START[s]),8,(s,j)) for s in range(3) for j in range(N)]
            jobs.extend((a['poses'][2],j*2425+2025,8,str(j)) for j in range(N))
        drv=h.Driver(jobs)
        np.random.default_rng=h.ZeroNoise
        try:live.csi_worker(drv,name,z['box'],[*a['tx'],d.w.sim.TX_HEIGHT],200000,5,[paths.reshape(-1,2)]*4)
        finally:np.random.default_rng=h._real
        clean,empty=[np.stack([v[str(j)] for j in range(N)]) for v in (drv.out,drv.empty)]
        assert clean.shape==(N,400,52) and np.isfinite(clean).all() and (empty.mean(-1)>0).all()
        if part=='test':
            first,ref=[np.stack([[v[s,j] for j in range(N)] for s in range(3)]) for v in (drv.out,drv.empty)]
            assert first.shape==(3,N,400,52) and np.isfinite(first).all() and (ref.mean(-1)>0).all()
            d.d.save(BASE/(name+'_radio.npz'),clean=first,empty=ref)
        d.d.save(dst,clean=clean,empty=empty)

def lane(i):
    subprocess.run([sys.executable,'-B',__file__,'lane',str(i),*sys.argv[1:]],check=True)

if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    d.d.AREA.mkdir(exist_ok=True,parents=True)
    if sys.argv[1]=='lane':
        for part in sys.argv[3:]:
            for row in d.w.read(OUT/(part+'.json'))[int(sys.argv[2])::4]:
                start=time.time()
                render(row,part)
                print(row['name'],round(time.time()-start,1),flush=True)
    else:
        for part in sys.argv[1:]:prepare(part)
        with ThreadPoolExecutor(4) as pool:list(pool.map(lane,range(4)))
