"""Follow-up layouts, isolated from both development and the 14-building study."""
from multiprocessing import Pool
import numpy as np
import t3_rooms as R
from t3_audit import save,OUT,read

MORE=OUT/'replication'
def create(i):
    R.AREAS=MORE
    return R.create(i)
if __name__=='__main__':
    MORE.mkdir(exist_ok=True)
    known={r['digest'] for r in read(OUT/'new.json').values()}
    for area in [f'Proc_{i:02d}' for i in range(1,49)]+[f'ProcT2_{i:02d}' for i in range(1,21)]:
        f=R.gp.sim.AREA_DIR/(area+'.npz')
        if f.is_file():
            with np.load(f) as z:known.add(R.digest(z['occ']))
    found={}
    with Pool(4) as pool:
        for r in pool.imap(create,range(41,161)):
            if r is None:continue
            assert r['digest'] not in known
            known.add(r['digest'])
            found[r['plan']['name']]=r
            if len(found)%10==0:print(len(found),flush=True)
            if len(found)==40:break
        assert len(found)==40
    save(MORE/'manifest.json',found)
