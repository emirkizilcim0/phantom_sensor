"""Fresh DIV5 radio extraction. One process per room, isolated and resumable."""
import sys
import json
import subprocess
import numpy as np
from tempfile import TemporaryDirectory
from t3_rooms import AREAS,OUT,read,STOPS,gp

CACHE=OUT/'paths'


def budget():
    import gpu_budget as g
    g.CAP_S,g.PHASE_CAP_S=1200.,None
    g.LEDGER,g.HEART=OUT/'gpu.jsonl',OUT/'.heartbeat.json'
    return g


def run(name,r):
    import gpua_extract as gx
    import gpua_pilot_extract as p
    import h4po_paths as h
    import v6_geometry_audit as geo
    gp.sim.AREA_DIR=AREAS
    geo.sim.AREA_DIR=AREAS
    gx.CACHE=CACHE
    points=np.array([[x,y,1.1] for x,y in r['positions_world']])
    with budget().Budget('T3 trace '+name,45) as b:
        b.watchdog()
        with TemporaryDirectory(prefix='mesh_',dir=OUT) as md:
            tr=h.RoomTracer(name,r['plan'],'robot_side',md)
            for s in STOPS:
                xy=np.asarray(r['stops_world'][s])
                for k in ('S','T' if s=='c' else 'E'):
                    b.check(25)
                    key=h.cache_key(kind=k,room=name,layout=r['digest'],stop=xy,pts=points,rays=1000000,seed=1)
                    fn=f'{k}_{name}_{s}'
                    if gx.done(fn,key):continue
                    assert not (CACHE/(fn+'.npz')).exists()
                    if k=='E':fields=p.rx_only(tr,xy,1000000,1)
                    else:fields=(gx.trace_chunks_tx if k=='T' else gx.trace_src_only)(tr,xy,points,1000000,1)
                    gx.save(fn,key,dict(room=name,kind=k,stop=s),fields)
                    assert gx.done(fn,key)
    print(name,budget().used_s(),flush=True)


if __name__=='__main__':
    CACHE.mkdir(exist_ok=True)
    rooms=read(OUT/'new.json')
    if len(sys.argv)>1:
        run(sys.argv[1],rooms[sys.argv[1]])
    else:
        for name in rooms:
            if budget().used_s()>770:raise RuntimeError('Reserved time for fitting')
            if not all((CACHE/f'{k}_{name}_{s}.npz').exists() for s in STOPS for k in ['S','T' if s=='c' else 'E']):
                subprocess.run([sys.executable,'-B','-u',__file__,name],check=True)
