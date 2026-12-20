"""New T21 splits with unchanged Transfer 16 walk and renderer."""
import sys,time,subprocess
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from functools import lru_cache
import numpy as np
import t16_data as gen
from t16_data import d,g

OUT=gen.OUT.parent/'transfer_21'
BASE=gen.BASE.parent/'transfer_21'
gen.OUT=g.OUT=d.OUT=d.d.OUT=g.audit.OUT=OUT
gen.BASE=g.BASE=d.BASE=d.d.BASE=g.audit.BASE=BASE
d.d.AREA=d.w.sim.AREA_DIR=BASE/'areas'

def matched(i):
    import t20_data as dual
    dual.BASE=d.BASE=d.d.BASE=BASE
    d.d.AREA=d.w.sim.AREA_DIR=BASE/'areas'
    for k in dual.routes:(BASE/k).mkdir(exist_ok=True)
    row=dual.candidate(i)
    if row:
        with np.load(BASE/'bend'/(row['name']+'_trip.npz')) as a:
            d.d.save(BASE/(row['name']+'_trip.npz'),**dict(a))
        return row

def prepare(part):
    if part!='val':
        from pathlib import Path
        import hashlib
        for path,digest in d.w.read(OUT/'lock.json').items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    seen=set()
    for i in (9,10,11,12,14,15,16,17,18,19,20,21):
        for k in ('train','val','test','map','matched'):
            path=OUT.parent/f'transfer_{i:02}'/(k+'.json')
            if path.exists() and path!=OUT/(part+'.json'):
                for r in d.w.read(path):seen.update([r['seed'],r['digest'],r['window_hash']])
    start,n={'val':(15501,20),'test':(15901,48),'matched':(16501,16)}[part]
    path=OUT/(part+'.json')
    if not path.exists():
        rows=[]
        with Pool(4) as pool:
            for r in pool.imap(matched if part=='matched' else gen.candidate,range(start,start+500)):
                if not r:continue
                ids=[r['seed'],r['digest'],r['window_hash']]
                if seen.intersection(ids):continue
                seen.update(ids);rows.append(r)
                if len(rows)==n:break
        assert len(rows)==n
        d.w.save(path,rows)
    if not (OUT/f'audit_{part}.json').exists():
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
        try:g.audit.audit(part)
        finally:d.w.lc.raycast=cast

def lane(i):
    subprocess.run([sys.executable,'-B',__file__,sys.argv[1],str(i)],check=True)

if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    d.d.AREA.mkdir(exist_ok=True,parents=True)
    part=sys.argv[1]
    if len(sys.argv)==3:
        for row in d.w.read(OUT/(part+'.json'))[int(sys.argv[2])::4]:
            start=time.time()
            # Same eligibility audit as T17. Only the original three windows are used.
            g.render_test(row)
            print(row['name'],round(time.time()-start,1),flush=True)
    else:
        prepare(part)
        with ThreadPoolExecutor(4) as pool:list(pool.map(lane,range(4)))
