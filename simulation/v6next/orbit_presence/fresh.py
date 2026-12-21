"""Isolated test geometry and current (50-packet) Pygame radio schedule."""
from common import *
import t23_data as t
import time,subprocess
from multiprocessing import Pool
from concurrent.futures import ThreadPoolExecutor
BASE=OUT/'data'
t.OUT=OUT
t.BASE=t.d.BASE=t.d.d.BASE=BASE
t.d.d.AREA=t.w.sim.AREA_DIR=BASE/'areas'

def plan():
    t.d.d.AREA.mkdir(exist_ok=True,parents=True)
    t.SPLIT={'test':(91001,24,'ordinary')}
    if not (OUT/'FROZEN_RULES.md').exists():
        (OUT/'FROZEN_RULES.md').write_bytes((HERE/'PLAN.md').read_bytes())
    t.plan('test')
    seen=t.seen_ids()
    old=len(seen)
    rows=read(OUT/'test.json')
    for r in rows:
        ids={r['seed'],r['digest'],r['window_hash']}
        assert seen.isdisjoint(ids)
        seen.update(ids)
    assert len(rows)==24
    print('prior identifiers checked',old,flush=True)
    if not (OUT/'test_lock.json').exists():
        save(OUT/'test_lock.json',{'ids':old,'manifest':sha(OUT/'test.json'),'script':sha(Path(__file__))})

def render(row):
    import robot_rx_interactive as live
    import t8p2_render as h
    name=row['name']
    dst=BASE/(name+'_radio.npz')
    if dst.exists():return
    assert live.sim.AREA_DIR==BASE/'areas'
    a=np.load(BASE/(name+'_trip.npz'))
    z=np.load(BASE/(name+'.npz'))
    jobs=[(a['poses'][s],int(j*2025+t.START[s]),8,f'{s}_{j}') for s in range(3) for j in range(8)]
    driver=h.Driver(jobs)
    np.random.default_rng=h.ZeroNoise
    try:
        live.csi_worker(driver,name,z['box'],[*a['tx'],t.w.sim.TX_HEIGHT],200000,5,[a['paths'].reshape(-1,2)]*4)
    finally:
        np.random.default_rng=h._real
    clean=np.stack([driver.out[q[-1]] for q in jobs]).reshape(3,8,400,52)
    empty=np.stack([driver.empty[q[-1]] for q in jobs]).reshape(3,8,52)
    assert np.isfinite(clean).all() and (empty.mean(-1)>0).all()
    t.d.d.save(dst,clean=clean,empty=empty)

if __name__=='__main__':
    lock=read(OUT/'lock.json')
    assert hashes()==lock['inputs']
    if len(sys.argv)==1:
        plan()
        def task(i):
            subprocess.run([sys.executable,'-B','-u',__file__,str(i)],check=True)
        with ThreadPoolExecutor(2) as ex:list(ex.map(task,range(2)))
    else:
        assert sha(OUT/'test.json')==read(OUT/'test_lock.json')['manifest']
        for row in read(OUT/'test.json')[int(sys.argv[1])::2]:
            tic=time.time()
            render(row)
            print(row['name'],round(time.time()-tic,2),flush=True)
