"""Replay T26 independently of the priority network and verify scores."""
from pathlib import Path
import hashlib,sys,json
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'simulation/v6next')]
import t26_eval as ref
import torch
from models.funnel import contains
OUT=ref.OUT.parent/'transfer_27'
BASE=ref.BASE.parent/'transfer_27'
def read(p):return json.loads(p.read_text())

@torch.no_grad()
def check():
    for path,h in read(OUT/'lock.json').items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==h
    seen=set()
    fields=('seed','digest','window_hash')
    for path in OUT.parent.glob('transfer_*/*.json'):
        if path.parent==OUT or path.stem not in ('train','val','test','matched','dev','map'):continue
        rows=read(path)
        if isinstance(rows,list):
            for row in rows:
                if isinstance(row,dict):seen.update(row.get(k) for k in fields)
    records={}
    for part in ('test','matched'):
        d=np.load(OUT/(part+'_predictions.npz'))
        r=read(OUT/(part+'_report.json'))
        rows=read(OUT/(part+'.json'))
        y=d['target']
        assert len(rows)*8==len(y)
        for j,row in enumerate(rows):
            keys={row[k] for k in fields}
            assert not keys&seen
            seen.update(keys)
            with np.load(BASE/(row['name']+'_trip.npz')) as trip:
                assert np.allclose(y[8*j:8*j+8],trip['paths'][:,-1]-trip['poses'][-1],atol=1e-5)
            with np.load(BASE/(row['name']+'_radio.npz')) as radio:
                assert np.array_equal(radio['last'],np.arange(8)*2025+np.array([[399],[1099],[2024]]))
        with patch.object(ref.s,'OUT',OUT),patch.object(ref.s,'BASE',BASE):
            z=ref.s.blind(ref.s.data(part))
        base=ref.model(z)
        assert np.array_equal(d['T26'],base['ids'])
        assert np.array_equal(np.sort(d['T27']),np.sort(base['ids']))
        assert np.allclose(d['sectors'],np.stack([base['primary'],base['secondary']],1))
        i=np.arange(len(y));donor=d['donor']
        assert np.array_equal(np.sort(donor),i) and (donor!=i).all() and (donor//8==i//8).all()
        hits=np.array([[contains(dict(zip(('direction','width_deg','near','far'),f)),np.zeros(2),p) for f in pair] for p,pair in zip(y,d['sectors'])])
        assert (hits.sum(1)<=1).all()
        pick=d['pick'];hit=hits[i,pick]
        assert np.isclose(hit.mean(),r['sector']['pick']['hit'])
        assert np.isclose(hits[:,0].mean(),r['sector']['base']['hit'])
        assert np.isclose(hits.any(1).mean(),r['sector']['pick']['union'])
        changes=(hit.astype(int)-hits[:,0]).reshape(-1,8).sum(1)
        result=dict(sector_improved_rooms=int((changes>0).sum()),sector_worse_rooms=int((changes<0).sum()),
                    first_before=int(hits[:,0].sum()),first_after=int(hit.sum()),any_sector=int(hits.sum()))
        for key in ('T26','T27'):
            e=np.linalg.norm(ref.XY[d[key]].astype(float)-y[:,None],axis=2)
            scores=r['center'][key]
            assert np.isclose(np.percentile(e[:,0],90),scores['p90'])
            assert np.isclose((e[:,0]<2).mean(),scores['first'])
            assert np.isclose((e[:,0]>6).mean(),scores['over6'])
            assert np.isclose((e.min(1)<2).mean(),scores['any3'])
            result[key]=dict(first=int((e[:,0]<2).sum()),any3=int((e.min(1)<2).sum()),over6=int((e[:,0]>6).sum()))
        records[part]=result
    print(records)
    (OUT/'checks.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':
    torch.set_num_threads(2);check()
