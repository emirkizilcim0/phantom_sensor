"""Reuse the T12 simulator with isolated T14 outputs and disjoint seeds."""
import sys
import t12_data as d
import t12_audit as audit
from concurrent.futures import ThreadPoolExecutor
import subprocess
import time

OUT=d.OUT.parent/'transfer_14'
BASE=d.BASE.parent/'transfer_14'
d.OUT=d.d.OUT=audit.OUT=OUT
d.BASE=d.d.BASE=audit.BASE=BASE
d.d.AREA=d.w.sim.AREA_DIR=BASE/'areas'
d.SPLIT={'train':(8101,48),'val':(8401,12),'test':(8701,32)}

def check(part):
    seen=set()
    for i in (9,10,11,12,14):
        for k in ('train','val','test','map'):
            path=OUT.parent/f'transfer_{i:02}'/(k+'.json')
            if path.exists() and path!=OUT/(part+'.json'):
                for r in d.w.read(path):seen.update([r['seed'],r['digest'],r['window_hash']])
    for r in d.w.read(OUT/(part+'.json')):
        ids=[r['seed'],r['digest'],r['window_hash']]
        assert not seen.intersection(ids)
        seen.update(ids)

def lane(i):
    subprocess.run([sys.executable,'-B',__file__,'lane',str(i),*sys.argv[1:]],check=True)

def render_test(row):
    """Only three mobile listens. Skip two unused fixed-Rx control renders."""
    import numpy as np
    import robot_rx_interactive as live
    import t8p2_render as h
    name=row['name']
    dest=BASE/f'{name}_radio.npz'
    if dest.exists():return
    with np.load(BASE/f'{name}_trip.npz') as a,np.load(BASE/f'{name}.npz') as z:
        jobs=[(a['poses'][s],int(j*2025+d.START[s]),8,f'{j}_{s}_{s}')
              for s in range(3) for j in range(d.N)]
        driver=h.Driver(jobs)
        np.random.default_rng=h.ZeroNoise
        try:
            live.csi_worker(driver,name,z['box'],[*a['tx'],d.w.sim.TX_HEIGHT],200000,5,[a['paths'].reshape(-1,2)]*4)
        finally:np.random.default_rng=h._real
        clean,empty=[np.stack([v[j[-1]] for j in jobs]).reshape(3,d.N,*v[jobs[0][-1]].shape)
                     for v in (driver.out,driver.empty)]
        assert clean.shape==(3,d.N,400,52) and np.isfinite(clean).all() and (empty.mean(-1)>0).all()
        d.d.save(dest,clean=clean,empty=empty)

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    if sys.argv[1]=='lane':
        for part in sys.argv[3:]:
            for row in d.w.read(OUT/(part+'.json'))[int(sys.argv[2])::4]:
                tic=time.time()
                if part=='test':render_test(row)
                else:d.render(row)
                print(row['name'],round(time.time()-tic,2),flush=True)
    else:
        for part in sys.argv[1:]:
            d.make(part)
            check(part)
            # Repeated fixed poses have identical empty LiDAR rays. Visibility
            # still checks the current body against every scheduled scan.
            from functools import lru_cache
            cast=d.w.lc.raycast
            @lru_cache(maxsize=128)
            def fixed(key,pose):
                return cast(current[0],d.np.asarray(pose))
            current=[None]
            def cached(win,pose):
                if current[0] is not win:
                    fixed.cache_clear()
                    current[0]=win
                return fixed(id(win),tuple(pose))
            d.w.lc.raycast=cached
            try:audit.audit(part)
            finally:d.w.lc.raycast=cast
        with ThreadPoolExecutor(4) as pool:list(pool.map(lane,range(4)))
