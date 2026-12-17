"""A fresh procedural holdout. Isolated from every earlier run."""
import sys,subprocess
from multiprocessing import Pool
import t4_rooms as R
from t4_rooms import read,save,PREV
OUT=PREV.parent/'transfer_05'
AREAS=OUT/'buildings'
def worker(i):
    R.AREAS=AREAS
    return R.generate(i)
def build():
    AREAS.mkdir(parents=True,exist_ok=True)
    (OUT/'paths').mkdir(exist_ok=True)
    old=set()
    for file in (PREV/'new.json',PREV/'replication/manifest.json',R.OUT/'rooms.json'):
        old.update(r['digest'] for r in read(file).values())
    for area in [f'Proc_{i:02d}' for i in range(1,49)]+[f'ProcT2_{i:02d}' for i in range(1,21)]:
        f=R.R.gp.sim.AREA_DIR/(area+'.npz')
        if f.exists():
            with R.np.load(f) as z:old.add(R.R.digest(z['occ']))
    with Pool(4) as p:
        old.update(p.map(R.aug,range(256)))
        rooms={}
        for r in p.imap(worker,range(1201,1241)):
            if r is None:continue
            assert r['digest'] not in old
            old.add(r['digest'])
            rooms[r['plan']['name']]=r
            if len(rooms)==12:break
    assert len(rooms)==12
    save(OUT/'rooms.json',rooms)
if __name__=='__main__':
    if not (OUT/'rooms.json').exists():build()
    R.OUT=OUT;R.AREAS=AREAS;R.PATHS=OUT/'paths'
    rooms=read(OUT/'rooms.json')
    if len(sys.argv)==3:R.extract()
    else:
        for name in rooms:
            if R.budget().used_s()>460:raise RuntimeError('trace cap')
            if len(list(R.PATHS.glob(f'*_{name}_*.npz')))<10:
                subprocess.run([sys.executable,'-B','-u',__file__,'trace',name],check=True)
