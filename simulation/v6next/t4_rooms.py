"""New partitions for regional Wi-Fi ranking. No reserved areas read."""
from multiprocessing import Pool
import sys,subprocess
import numpy as np
import t3_rooms as R
from t3_audit import OUT as PREV,read,save
import t3_trace as trace

OUT=PREV.parent/'transfer_04'
AREAS=OUT/'buildings'
PATHS=OUT/'paths'

def generate(i):
    R.AREAS=AREAS
    return R.create(i)

def aug(i):
    return R.digest(R.pb.build(523000+i,v2=(i%5==0))[0]['occ'])

def build():
    AREAS.mkdir(exist_ok=True,parents=True)
    PATHS.mkdir(exist_ok=True)
    known={r['digest'] for f in ['new.json','replication/manifest.json'] for r in read(PREV/f).values()}
    for area in [f'Proc_{i:02d}' for i in range(1,49)]+[f'ProcT2_{i:02d}' for i in range(1,21)]:
        f=R.gp.sim.AREA_DIR/(area+'.npz')
        if f.is_file():
            with np.load(f) as z:known.add(R.digest(z['occ']))
    selected={}
    with Pool(4) as pool:
        known.update(pool.map(aug,range(256)))
        for i,r in enumerate(pool.imap(generate,range(801,901)),801):
            if r is None:continue
            assert r['digest'] not in known
            known.add(r['digest'])
            part='extra' if len(selected)<16 else 'new'
            r['part']=part
            selected[r['plan']['name']]=r
            print(i,part,len(selected),r['n'],flush=True)
            if len(selected)==44:break
    assert len(selected)==44
    save(OUT/'rooms.json',selected)

def budget():
    trace.OUT=OUT
    g=trace.budget()
    g.CAP_S=1800.
    return g

def extract():
    rooms=read(OUT/'rooms.json')
    trace.AREAS=AREAS
    trace.OUT=OUT
    trace.CACHE=PATHS
    if len(sys.argv)==3:
        name=sys.argv[2]
        # Reduce simultaneous virtual probe count on the 8 GB card. Keep the
        # same one-million-ray solves, ray seed, target set and geometry.
        import gpua_extract as gx
        if int(name.rsplit('_',1)[-1])>=820:gx.CHUNK=8
        trace.run(name,rooms[name])
    else:
        for name,r in rooms.items():
            if budget().used_s()>1030:raise RuntimeError('Fitting reserve')
            if not all((PATHS/f'{k}_{name}_{s}.npz').exists() for s in R.STOPS for k in ['S','T' if s=='c' else 'E']):
                subprocess.run([sys.executable,'-B','-u',__file__,'trace',name],check=True)

if __name__=='__main__':
    if len(sys.argv)==1:build()
    extract()
