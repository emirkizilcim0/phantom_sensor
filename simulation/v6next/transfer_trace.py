"""Extract only missing, development-only paths to a separate experiment folder."""
import json
import sys
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from transfer_plan import OUT, NEW, META, STOPS, EXTRA, VAL, FRESH


def budget():
    import gpu_budget as GB
    GB.CAP_S, GB.PHASE_CAP_S = 1200., None
    GB.LEDGER, GB.HEART = OUT/'gpu.jsonl', OUT/'.pulse.json'
    return GB


def run(rn):
    import gpua_extract as gx
    import gpua_pilot_extract as pilot
    import h4po_paths as hp
    assert rn in EXTRA+VAL+FRESH
    gb=budget()
    gx.CACHE=NEW
    r=META[rn]
    manifest=json.loads((OUT/'split.json').read_text())['rooms'][rn]
    pts=np.array([[x,y,hp.REF_Z[1]] for x,y in r['positions_world'][:manifest['n']]])
    with gb.Budget('transfer trace '+rn,35) as b:
        b.watchdog()
        with TemporaryDirectory(prefix='scene_',dir=OUT) as temp:
            tr=hp.RoomTracer(rn,gx.plan_rooms()[rn],'robot_side',temp)
            for stop in STOPS:
                v=np.array(r['stops'][stop],float)
                for kind in ('S','T' if stop=='c' else 'E'):
                    key=hp.cache_key(kind='gpub_'+kind,room=rn,stop=r['stops'][stop],
                                     pts=pts if kind!='E' else None,rays=1000000,seed=1)
                    name=f'{kind}_{rn}_{stop}'
                    if gx.done(name,key):
                        continue
                    assert not (NEW/(name+'.npz')).exists()
                    b.check(20)
                    if kind=='E':
                        fields=pilot.rx_only(tr,v,1000000,1)
                    else:
                        trace=gx.trace_src_only if kind=='S' else gx.trace_chunks_tx
                        fields=trace(tr,v,pts,1000000,1)
                    gx.save(name,key,dict(kind=kind,room=rn,stop=stop,n=len(pts)),fields)
                    assert gx.done(name,key)
    print(rn,'complete',gb.used_s(),flush=True)


if __name__=='__main__':
    NEW.mkdir(exist_ok=True)
    if len(sys.argv)==2:
        run(sys.argv[1])
    else:
        for name in EXTRA+VAL+FRESH:
            if budget().used_s()>710:
                raise RuntimeError("Reserve training time")
            subprocess.run([sys.executable,'-B','-u',__file__,name],check=True)
