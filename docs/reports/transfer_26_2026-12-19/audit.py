"""Independent geometry check and T24 replay from held-out traces."""
from pathlib import Path
import sys,hashlib,json
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'slam_out/v6_next/transfer_26'
BASE=Path('D:/kiroshi_cache/v6_next/transfer_26')
def read(path):return json.loads(path.read_text())
def check_geometry(a,y):
    direction,width,low,high=a.T
    d=np.linalg.norm(y,axis=1)
    included=(y[:,0]*np.cos(direction)+y[:,1]*np.sin(direction)>=d*np.cos(width*np.pi/360)-1.e-11)
    return included&(low<=d+1e-11)&(high>=d-1e-11),width*np.pi*(high**2-low**2)/360

def audit():
    for path,digest in read(OUT/'lock.json').items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest
    fields=('seed','digest','window_hash')
    seen=set()
    for f in OUT.parent.glob('transfer_*/*.json'):
        if f.parent==OUT or f.stem not in ('train','val','matched','test','dev','map'):continue
        rows=read(f)
        if isinstance(rows,list):
            for row in rows:
                if isinstance(row,dict):seen.update(row.get(k) for k in fields)
    sys.path.insert(0,str(ROOT/'simulation/v6next'))
    import t24_eval as t24
    import torch
    torch.set_num_threads(3)
    checks={}
    for part in ('test','matched'):
        rows=read(OUT/(part+'.json'))
        report=read(OUT/(part+'_report.json'))
        a=np.load(OUT/(part+'_predictions.npz'))
        y=a['target']
        assert len(rows)*8==len(y)
        for j,row in enumerate(rows):
            keys={row[key] for key in fields}
            assert not keys.intersection(seen)
            seen.update(keys)
            with np.load(BASE/(row['name']+'_trip.npz')) as b:
                assert np.allclose(y[8*j:8*j+8],b['paths'][:,-1]-b['poses'][2],atol=1e-5)
            with np.load(BASE/(row['name']+'_radio.npz')) as b:
                assert np.array_equal(b['last'],np.arange(8)*2025+np.array([[399],[1099],[2024]]))
        i=np.arange(len(y))
        assert np.array_equal(np.sort(a['donor']),i) and (a['donor']!=i).all() and (a['donor']//8==i//8).all()
        with torch.no_grad(),patch.object(t24.s,'OUT',OUT),patch.object(t24.s,'BASE',BASE):
            z=t24.s.blind(t24.s.data(part))
            scan=t24.registered(z['scan'],z['tx'][:,-1:]-z['tx'])
            ref=t24.tf.t19(z)
            q=t24.methods(ref['T19'],ref['raw19'].half().float(),scan)[0]['T24']
            assert np.array_equal(q.numpy(),a['ids'])
        pts=t24.t.GRID[q].numpy().astype(float)
        hits={};area={}
        for name in ('base','single','primary','secondary','ring'):
            hits[name],area[name]=check_geometry(a[name],y)
            assert hits[name].sum()==report['counts'][name]
        assert check_geometry(a['primary'],pts[:,0])[0].all()
        assert not (hits['primary']&hits['secondary']).any()
        gap=np.degrees(np.arccos(np.clip(np.cos(a['primary'][:,0]-a['secondary'][:,0]),-1,1)))-(a['primary'][:,1]+a['secondary'][:,1])/2
        assert gap.min()>9.999999
        total=area['primary']+area['secondary']
        assert np.max(abs(total-area['base']))<1e-9
        inside=hits['primary']|hits['secondary']
        assert inside.sum()==report['counts']['split']
        gain=(inside.astype(int)-hits['base']).reshape(-1,8).sum(1)
        err=np.linalg.norm(pts-y[:,None],axis=2)
        assert np.isclose((err.min(1)<2).mean(),report['center_metrics']['any3'])
        checks[part]=dict(unchanged_centers=len(y),minimum_gap_deg=gap.min(),
            improved=int((gain>0).sum()),tied=int((gain==0).sum()),worse=int((gain<0).sum()),
            both_missed=int((~inside&~hits['base']).sum()),large=int((err[:,0]>6).sum()),
            large_in_funnels=int(((err[:,0]>6)&inside).sum()),large_in_base=int(((err[:,0]>6)&hits['base']).sum()))
    print(checks)
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2))
if __name__=='__main__':audit()
