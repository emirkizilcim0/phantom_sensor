"""Eight continuous seconds from the unmodified Pygame worker, isolated D: cache."""
import sys,subprocess,time,json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import t9_data as d
from t9_data import w,m
OUT=d.OUT.parent/'transfer_11'
BASE=d.BASE.parent/'transfer_11'
d.OUT=OUT;d.BASE=BASE;d.AREA=BASE/'areas'
w.sim.AREA_DIR=d.AREA
d.PART={'train':(6201,6300,24),'val':(6301,6400,8),'test':(6601,6700,24)}

def extend(r):
    path=BASE/(r['name']+'_long.npz')
    if path.exists():return
    with np.load(BASE/(r['name']+'.npz')) as z:
        s=z['s'];win=w.sim.load_window(r['name'],z['box'])
        clear=z['clear'];ij=np.argwhere(clear>.43)
        pos=win.origin+(ij[:,::-1]+.5)*win.res
        dist=np.linalg.norm(pos-s,axis=1)
        ok=(dist>1.2)&(dist<6.3)
        loc=ij[ok];pos=pos[ok]
        hid=np.concatenate([m.hidden(win,[s],a,.43) for a in np.array_split(pos,12)])
        mask=np.zeros_like(clear,bool);mask[tuple(loc[hid].T)]=True
        rng=np.random.default_rng(r['seed']+815)
        paths=[]
        for _ in range(400):
            q=m.walk_long(mask,win,rng,pos[hid],nseg=8)
            if q is None or any(np.linalg.norm(p[-1]-q[-1])<.85 for p in paths):continue
            if not m.hidden(win,[s],q,.36).all():continue
            paths.append(q)
            if len(paths)==10:break
        assert len(paths)==10,r['name']
        d.save(path,paths=paths)

def check():
    seen=set()
    for folder in [OUT.parent/'transfer_09',OUT.parent/'transfer_10',OUT]:
        for part in ['train','val','test','map']:
            file=folder/(part+'.json')
            if not file.exists():continue
            for r in w.read(file):
                ids=(r['digest'],r['seed'],r['window_hash'])
                assert not seen.intersection(ids)
                seen.update(ids)

def render(r):
    import t8p2_render as helper
    import robot_rx_interactive as live
    name=r['name']
    assert live.sim.AREA_DIR==d.AREA
    extend(r)
    z=np.load(BASE/(name+'.npz'))
    walk=np.load(BASE/(name+'_long.npz'))['paths'].reshape(-1,2)
    for i,tx in enumerate(z['tx']):
        dst=BASE/f'{name}_tx{i}.npz'
        if dst.exists():continue
        drv=helper.Driver([(z['s'],j*800,16,str(j)) for j in range(10)])
        np.random.default_rng=helper.ZeroNoise
        try:
            live.csi_worker(drv,name,z['box'],[*tx,w.sim.TX_HEIGHT],200000,5,[walk]*4)
        finally:
            np.random.default_rng=helper._real
        a=np.stack([drv.out[str(j)] for j in range(10)])
        b=np.stack([drv.empty[str(j)] for j in range(10)])
        assert a.shape==(10,800,52) and np.isfinite(a).all() and (b.mean(1)>0).all()
        d.save(dst,clean=a,empty=b,tx=tx)

if __name__=='__main__':
    if sys.argv[1]=='lane':
        for part in sys.argv[3:]:
            for r in w.read(OUT/(part+'.json'))[int(sys.argv[2])::4]:
                start=time.time();render(r)
                print(part,r['name'],round(time.time()-start,1),flush=True)
    else:
        for part in sys.argv[1:]:
            d.make(part);check()
        def one(i):subprocess.run([sys.executable,'-B',__file__,'lane',str(i),*sys.argv[1:]],check=True)
        with ThreadPoolExecutor(4) as pool:list(pool.map(one,range(4)))
