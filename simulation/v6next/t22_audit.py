"""Independent cache and time audit. Run after rendering and before scoring."""
import numpy as np
from pathlib import Path
import json
root=Path(__file__).resolve().parents[2]/'slam_out/v6_next'
out=root/'transfer_22'
base=Path('D:/kiroshi_cache/v6_next/transfer_22')
rows=json.loads((out/'test.json').read_text())
assert len(rows)==32
for k in ('seed','digest','window_hash'):
    keys={x[k] for x in rows}
    assert len(keys)==32
    for path in root.glob('transfer_*/*.json'):
        if path.stem not in ('train','val','test','matched','map') or path==out/'test.json':continue
        data=json.loads(path.read_text())
        if isinstance(data,list):assert not any(isinstance(x,dict) and x.get(k) in keys for x in data),path
stats=[]
for r in rows:
    name=r['name']
    def read(route,kind):
        with np.load(base/route/(name+'_'+kind+'.npz')) as z:return dict(z)
    a,b=read('bend','trip'),read('stay','trip')
    x,y=read('bend','radio'),read('stay','radio')
    for k in ('tx','paths'):assert np.array_equal(a[k],b[k])
    assert np.array_equal(a['ranges'][-1],b['ranges'][-1])
    assert (b['poses']==a['poses'][-1]).all()
    assert np.allclose(np.linalg.norm(a['poses']-b['poses'],axis=1),[2**.5,1,0])
    for trip,radio in [(a,x),(b,y)]:
        assert np.array_equal(trip['poses'],radio['positions'])
        assert np.array_equal(radio['anchors'],[0,50,100,150,200,250,300,350,360,370,380,390,399])
        assert radio['clean'].shape==(3,8,400,52)
    for k in ('clean','empty'):assert np.array_equal(x[k][-1],y[k][-1])
    for q1,q2 in a['paths'].reshape(4,2,2025,2):
        v1=q1[1975:2025]-b['poses'][0]
        v2=q2[1975:2025]-b['poses'][0]
        theta=np.angle((v1[:,0]+1j*v1[:,1])/(v2[:,0]+1j*v2[:,1]),deg=True)
        def gap(center):
            return np.max(np.abs(np.linalg.norm(q1[1975:]-center,axis=1)-np.linalg.norm(q2[1975:]-center,axis=1)))
        stats.append([gap(b['poses'][0]),gap(a['tx']),np.abs(theta).min()])
a=np.array(stats)
assert len(a)==128 and a[:,:2].max()<=.5 and a[:,2].min()>=90
result=dict(pairs=len(a),max_rx_gap=a[:,0].max(),max_tx_gap=a[:,1].max(),min_angle=a[:,2].min(),
            checked_pair_times=len(a)*50,unique_windows=len(rows)*8*5)
print(result)
(out/'replay_audit.json').write_text(json.dumps(result,indent=2))
