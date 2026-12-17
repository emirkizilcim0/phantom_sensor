"""T5 cache verification (CPU): exact cache keys, metadata, per-site arrays, receiver pose, windows, ledger."""
import sys,json
import numpy as np
sys.path[:0]=['simulation/v6next','simulation/robot_testing','simulation','.']
import t4_rooms as R
from t3_rooms import STOPS
import h4po_paths as h
import gpua_extract as gx
OUT=R.PREV.parent/'transfer_05'
gx.CACHE=OUT/'paths'
rooms=R.read(OUT/'rooms.json')
led=[json.loads(l) for l in open(OUT/'gpu.jsonl')]
ended={l['tag'] for l in led if l['kind']=='end' and l.get('how')=='ok'}
rep={}
for name,r in rooms.items():
    pts=np.array([[x,y,1.1] for x,y in r['positions_world']])
    st=r['routes']['DIV5']['stops']; win=r['routes']['DIV5']['windows']
    assert st==list(STOPS),st
    assert len(win)==5 and all(w['k1']-w['k0']==1000 for w in win),win
    ok=[]
    for s in STOPS:
        for k in ('S','T' if s=='c' else 'E'):
            fn=f'{k}_{name}_{s}'
            key=h.cache_key(kind=k,room=name,layout=r['digest'],stop=np.asarray(r['stops_world'][s]),pts=pts,rays=1000000,seed=1)
            assert gx.done(fn,key),fn
            with np.load(gx.CACHE/(fn+'.npz')) as z:
                meta=json.loads(str(z['meta'])); keys=set(z.files)
                assert meta['room']==name and meta['kind']==k and meta['stop']==s
                if k in('S','T'):
                    field='out' if k=='S' else 'inc'
                    assert all(f'{field}/{q}' in keys for q in range(r['n'])),fn
                    assert not any(f'{field}/{q}' in keys for q in range(r['n'],r['n']+3))
                if k in('T','E'):
                    tr=z['txrx'] if 'txrx' in keys else None
                    assert tr is not None,fn
            ok.append(fn)
    rep[name]=dict(files=len(ok),sites=r['n'],trace_logged=('T3 trace '+name) in ended,
                   windows=[[w['k0'],w['k1']] for w in win],mission_s=r['routes']['DIV5']['mission_s'])
    assert rep[name]['trace_logged'],name
json.dump(dict(rooms=rep,total_files=sum(v['files'] for v in rep.values()),
               ledger_used_s=round(sum(l.get('seconds',0) for l in led if l['kind'] in('end','crash_charge')),1)),open(OUT/'run/cache_check.json','w'),indent=1)
print('verified',sum(v['files'] for v in rep.values()),'files in',len(rep),'rooms')
