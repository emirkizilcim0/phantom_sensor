"""One local GPU job at a time. A missing or malformed cache blocks all subsequent jobs."""
import subprocess
from pathlib import Path
import sys,time,json
import numpy as np
from t4_rooms import OUT,PATHS,read,budget,R

def ready():
    if len(list(PATHS.glob('*.npz')))!=440:return False
    try:
        j=[json.loads(v) for v in (OUT/'gpu.jsonl').read_text().splitlines() if v.strip()]
    except (PermissionError,json.JSONDecodeError):
        return False
    return bool(j) and j[-1]['kind']=='end' and j[-1]['how']=='ok'

def check():
    assert read(OUT/'preflight.json')['unique_test']==28
    assert read(OUT/'floor_selection.json')['weight']>0
    for name,r in read(OUT/'rooms.json').items():
        for s in R.STOPS:
            for kind in ['S','T' if s=='c' else 'E']:
                with np.load(PATHS/f'{kind}_{name}_{s}.npz') as z:
                    mt=json.loads(str(z['meta']))
                    assert mt['room']==name and mt['kind']==kind and mt['stop']==s
                    assert np.linalg.norm(z['rx'][:2]-r['stops_world'][s])<1e-4
                    if kind=='S':
                        assert all(f'out/{i}' in z for i in range(r['n']))
                    else:assert 'txrx' in z
    print('checked all 440 files',flush=True)

def call(script,*args):
    print('launch',script,*args,flush=True)
    subprocess.run([sys.executable,'-B','-u',str(Path(__file__).with_name(script+'.py')),*args],check=True)

if __name__=='__main__':
    deadline=time.monotonic()+1500
    while not ready():
        if time.monotonic()>deadline:raise RuntimeError('Missing files')
        # Only the renderer should read its in-progress heartbeat. Independent
        # caps on each stage remain active even if this watcher exits.
        time.sleep(4)
    check()
    for p in ('train','val'):
        if not (OUT/f'{p}.npz').is_file():call('t4_signal',p)
    if not (OUT/'rank_selection.json').is_file():call('t4_rank')
    if not (OUT/'new.npz').is_file():call('t4_signal','new')
    print('done',budget().used_s(),flush=True)
