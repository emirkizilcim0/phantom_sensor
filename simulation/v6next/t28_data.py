"""Larger unseen procedural scenes. Run this file directly for Windows spawn."""
import sys, subprocess
from multiprocessing import Pool
import t24_data as a
from t24_data import g,w,np
BASE=a.BASE.parent/'transfer_28'
OUT=a.OUT.parent/'transfer_28'
a.BASE=g.BASE=g.d.BASE=g.d.d.BASE=BASE
a.OUT=g.OUT=OUT
a.AREA=g.d.d.AREA=w.sim.AREA_DIR=BASE/'areas'
a.SIZES=(12.,12.5,13.)
def prepare(part):
    path=OUT/(part+'.json')
    start,n,kind={'test':(40001,36,'ordinary'),'matched':(42001,18,'matched')}[part]
    seen=g.seen_ids()
    if part=='matched':
        for r in w.read(OUT/'test.json'):seen.update([r['seed'],r['digest'],r['window_hash']])
    if not path.exists():
        need={s:n//3 for s in a.SIZES}
        rows=[]
        with Pool(3,maxtasksperchild=16) as pool:
            for r in pool.imap(g.candidate,[(i,kind) for i in range(start,start+1900)]):
                if not r:continue
                size=a.width(int(r['name'][3:]))
                keys=[r[k] for k in ('seed','digest','window_hash')]
                if not need[size] or seen.intersection(keys):continue
                seen.update(keys);need[size]-=1;rows.append(dict(r,size=size))
                if len(rows)%3==0:print(part,len(rows),need,flush=True)
                if len(rows)==n:break
        assert len(rows)==n
        w.save(path,rows)
    rows=w.read(path)
    assert len(rows)==n
    if not (OUT/('audit_'+part+'.json')).exists():
        with Pool(3) as pool:pool.map(g.audit,rows)
        for r in rows:
            with np.load(BASE/(r['name']+'.npz')) as z:
                assert np.allclose(np.array(z['clear'].shape)*z['res'],r['size'])
        w.save(OUT/('audit_'+part+'.json'),dict(buildings=n,walks=8*n,visible=0,intersections=0))
    for i in range(0,n,4):
        chunk=rows[i:i+4]
        if all((BASE/(r['name']+'_radio.npz')).exists() for r in chunk):
            for r in chunk:a.validate(r)
        else:subprocess.run([sys.executable,'-B',__file__,part,str(i)],check=True)
if __name__=='__main__':
    assert (OUT/'PLAN.md').exists()
    a.AREA.mkdir(exist_ok=True,parents=True)
    if len(sys.argv)==1:
        for part in ('test','matched'):prepare(part)
    else:
        for r in w.read(OUT/(sys.argv[1]+'.json'))[int(sys.argv[2]):int(sys.argv[2])+4]:
            g.render(r,jobs=g.JOBS[:3]);a.validate(r)
            print(r['name'],'verified',flush=True)
