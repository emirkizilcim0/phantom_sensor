"""Paired Tx/body/Rx paths in new procedural layouts. Only one listen per room."""
import sys,time,shutil
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import t6_walk as w
ROOT=w.ROOT
BASE=ROOT/'slam_out/v6_next/transfer_07'
sys.path[:0]=[str(ROOT/'simulation'),str(ROOT/'simulation/robot_testing')]
RAYS=200000
def cache(name,step,seed):
    return BASE/f'{name}_r{RAYS}_s{step}_{seed}.npz'
def init():
    BASE.mkdir(exist_ok=True)
    (BASE/'buildings').mkdir(exist_ok=True)
    path=BASE/'rooms.json'
    if path.exists():return w.read(path)
    old=w.read(w.OUT/'rooms.json')
    used={r['digest'] for r in old+w.read(w.OUT/'device_rooms.json')}
    tr=[dict(r,source=str(w.OUT.relative_to(ROOT))) for r in old if r['part']!='test']
    origin=w.OUT,w.AREAS
    w.OUT,w.AREAS=BASE,BASE/'buildings'
    try:
        for i in range(401,451):
            r=w.plan(i)
            if r and r['digest'] not in used:
                tr.append(dict(r,source=str(BASE.relative_to(ROOT)),part='test'))
                used.add(r['digest'])
            if len(tr)==44:break
    finally:w.OUT,w.AREAS=origin
    assert len(tr)==44
    w.save(path,tr)
    return tr
def run(meta,step=50,seed=1):
    n=meta['name']
    dst=cache(n,step,seed)
    if dst.exists():return
    assert shutil.disk_usage(BASE).free>2_000_000_000
    import h4po_paths as hp
    import v6_geometry_audit as geo
    import h4po_dataset as d
    folder=ROOT/meta['source']
    geo.sim.AREA_DIR=w.sim.AREA_DIR=folder/'buildings'
    z=np.load(folder/(n+'.npz'))
    r=z['robot']
    plan=dict(area=n,window=meta['window'],wall_material='plasterboard',tx={'one':z['tx'].tolist()},stops=[r.tolist()]*3)
    q=z['walk'][:6,400:801:step].reshape(-1,2)
    pts=np.c_[q,np.full(len(q),1.10)]
    rows=[];keep=[];empty=[]
    with TemporaryDirectory(prefix='t7_') as tmp:
        tr=hp.RoomTracer(n,plan,'one',tmp)
        for i in range(0,len(pts),12):
            out=tr.trace_stop(r,pts[i:i+12],RAYS,seed)
            empty.append(d.empty_cfr(out['txrx']))
            for a,b in zip(out['inc'],out['out']):
                pair=[]
                for m in (a,b):
                    x,p=d.prune(m,nmax=12)
                    pair.append(np.pad(x,((0,12-len(x)),(0,0))))
                    keep.append(p)
                rows.append(pair)
    assert np.isfinite(rows).all() and np.isfinite(empty).all() and np.linalg.norm(empty[0])>0
    with dst.open('xb') as f:
        np.savez_compressed(f,rows=rows,keep=keep,static=empty,pts=pts,rays=RAYS,seed=seed,step=step,digest=meta['digest'])
    import drjit as dr
    dr.flush_malloc_cache()
if __name__=='__main__':
    rooms=init()
    start=time.time()
    for j,r in enumerate(rooms[:1] if '--pilot' in sys.argv else rooms):
        if time.time()-start>480:break
        run(r)
        print(j,r['name'],round(time.time()-start,1),flush=True)
