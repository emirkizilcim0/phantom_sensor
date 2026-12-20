"""Read back saved picks and flags, verify split separation, summarize switches."""
from pathlib import Path
import json
import numpy as np
from t24_views import OUT,BASE,XY
def read(p):return json.loads(p.read_text())

def audit():
    old=set()
    for f in OUT.parent.glob('transfer_*/*.json'):
        if f.parent==OUT or f.stem not in ('train','test','map','matched','val','dev'):continue
        data=read(f)
        if isinstance(data,list):
            for r in data:
                if isinstance(r,dict):
                    old.update(r.get(k) for k in ('seed','digest','window_hash'))
    result={}
    for part in ('test','matched'):
        rows=read(OUT/(part+'.json'))
        a=np.load(OUT/(part+'_predictions.npz'))
        y=a['target'];valid=a['labels'][:,1];inside=a['labels'][:,0]
        for j,row in enumerate(rows):
            keys={row[k] for k in ('seed','digest','window_hash')}
            assert not keys.intersection(old)
            old.update(keys)
            with np.load(BASE/(row['name']+'_trip.npz')) as b:
                assert np.allclose(y[8*j:8*j+8],b['paths'][:,-1]-b['poses'][2])
        ref=a['T19_ids'];ids=a['T24_ids']
        assert np.array_equal(np.sort(ref,axis=1),np.sort(ids,axis=1))
        def errors(p):return np.linalg.norm(XY[p]-y[:,None],axis=-1)
        x=errors(ref)[:,0];z=errors(ids)[:,0]
        def count(mask):return int(mask.sum())
        def change(u,v):return [count(u&~v),count(~u&v)]
        i=np.arange(len(x))
        report=read(OUT/(part+'_report.json'))
        for name in ('T19','T24','replace','radial'):
            pick=a[name+'_ids']
            e=errors(pick)
            scores=report['scores'][name]
            assert np.isclose(np.percentile(e[:,0],90),scores['p90'])
            assert np.isclose((e.min(1)<2).mean(),scores['any3'])
            assert np.isclose((e[:,0]>6).mean(),scores['over6'])
        movement=np.linalg.norm(a['offset'],axis=1)
        result[part]=dict(changes=count(ref[:,0]!=ids[:,0]),inside_change=change(inside[i,ref[:,0]],inside[i,ids[:,0]]),
            over6_change=change(x>6,z>6),hits_change=change(x<2,z<2),
            outside_before_after=[count(~inside[i,q[:,0]]) for q in (ref,ids)],
            clear_before_after=[count(valid[i,q[:,0]]) for q in (ref,ids)],
            all_far=count(errors(ids).min(1)>6),offset_min_max=[float(movement.min()),float(movement.max())])
    (OUT/'independent_check.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':audit()
