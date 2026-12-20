"""Disjoint T15 missions. Reuse the original three-listen path and radio simulation."""
import sys,time,subprocess
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import t14_data as prev

d=prev.d
OUT=prev.OUT.parent/'transfer_15'
BASE=prev.BASE.parent/'transfer_15'
prev.OUT=d.OUT=d.d.OUT=prev.audit.OUT=OUT
prev.BASE=d.BASE=d.d.BASE=prev.audit.BASE=BASE
d.d.AREA=d.w.sim.AREA_DIR=BASE/'areas'
d.SPLIT={'train':(9101,32),'val':(9401,12),'test':(9701,40)}

def prepare(part):
    d.make(part)
    prev.check(part)
    for other in d.SPLIT:
        if other!=part and (OUT/(other+'.json')).exists():
            for key in ('seed','digest','window_hash'):
                def ids(k):return {r[key] for r in d.w.read(OUT/(k+'.json'))}
                assert ids(part).isdisjoint(ids(other))
    cast=d.w.lc.raycast
    winref=[None]
    @lru_cache(maxsize=128)
    def fixed(pose):return cast(winref[0],d.np.asarray(pose))
    def cached(win,pose):
        if winref[0] is not win:
            fixed.cache_clear()
            winref[0]=win
        return fixed(tuple(pose))
    d.w.lc.raycast=cached
    try:prev.audit.audit(part)
    finally:d.w.lc.raycast=cast

def lane(i):
    subprocess.run([sys.executable,'-B',__file__,'lane',str(i),*sys.argv[1:]],check=True)

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    if sys.argv[1]=='lane':
        for part in sys.argv[3:]:
            for row in d.w.read(OUT/(part+'.json'))[int(sys.argv[2])::4]:
                tic=time.time()
                prev.render_test(row)
                print(row['name'],round(time.time()-tic,2),flush=True)
    else:
        for part in sys.argv[1:]:prepare(part)
        with ThreadPoolExecutor(4) as pool:list(pool.map(lane,range(4)))
