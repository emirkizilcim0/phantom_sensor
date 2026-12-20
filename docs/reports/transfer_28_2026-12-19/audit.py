"""Recheck fresh split identities, labels, clearance, metric definitions and timing."""
from pathlib import Path
import hashlib,sys,json
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'simulation/v6next')]
import t26_eval as ref
import torch
from models.funnel import contains
OUT=ref.OUT.parent/'transfer_28'
BASE=ref.BASE.parent/'transfer_28'
def read(p):return json.loads(p.read_text())

def clearance(z,points):
    i,j=np.floor((points+z['s']-z['origin'])/z['res']).astype(int).T
    m=z['clear']
    ok=(j>=0)&(j<m.shape[0])&(i>=0)&(i<m.shape[1])
    result=np.full(len(i),-1.)
    result[ok]=m[j[ok],i[ok]]
    return result

def inside(fs,pts):
    return np.array([contains(dict(zip(('direction','width_deg','near','far'),a)),np.zeros(2),p)
                     for a,p in zip(fs,pts)])

def scores(d,rows,r,variant):
    new=variant=='T28'
    y=d['target']
    pred=ref.XY[d['q' if new else 'ids']].astype(float)
    if new:pred[:,0]=d['point']
    sector=d['sector' if new else 'single']
    errors=np.linalg.norm(pred-y[:,None],axis=2)
    dist=errors[:,0]
    vals=[]
    for j,row in enumerate(rows):
        with np.load(BASE/(row['name']+'.npz')) as z:
            vals.extend(clearance(z,pred[j*8:j*8+8].reshape(-1,2)))
    clearance_m=np.array(vals).reshape(len(y),3)
    c=clearance_m[:,0]
    valid=c>.30
    hits=inside(sector,y)
    if not new:
        assert np.array_equal(clearance_m>.30,d['ok'][np.arange(len(y))[:,None],d['ids']])
    checks=dict(first=(dist<2).mean(),valid_hit=((dist<2)&valid).mean(),valid=valid.mean(),
                within1=(dist<1).mean(),median=np.median(dist),p90=np.percentile(dist,90),
                over6=(dist>6).mean(),any3=(errors.min(1)<2).mean(),funnel=hits.mean(),
                clear_hit=((errors<2)&(clearance_m>.30)).any(1).mean())
    for k,v in checks.items():assert np.isclose(v,r[variant][k]),(k,v,r[variant][k])
    if new:assert inside(sector,pred[:,0]).all()
    result=dict(outside=int((c<0).sum()),blocked=int((c==0).sum()),
                insufficient=int(((c>0)&~valid).sum()),clear=int(valid.sum()),
                funnel_hits=int(hits.sum()),first_hits=int((dist<2).sum()),large=int((dist>6).sum()),
                clear_and_close=int((valid&(dist<2)).sum()),
                clear_and_person_in_funnel=int((valid&hits).sum()),
                severe_despite_clearance=int((valid&(dist>6)).sum()))
    if new:
        # Exploratory only. All cases remain in the primary comparison.
        high=d['confidence']>=.8
        result['clearance_score_at_least_80pct']=dict(
            count=int(high.sum()),clear=int((high&valid).sum()),
            clear_and_close=int((high&valid&(dist<2)).sum()),
            large=int((high&(dist>6)).sum()))
    return result

@torch.no_grad()
def check():
    for path,h in read(OUT/'lock.json').items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==h
    seen=set()
    fields=('seed','digest','window_hash')
    for path in OUT.parent.glob('transfer_*/*.json'):
        if path.parent==OUT:continue
        try:rows=read(path)
        except (ValueError,UnicodeError):continue
        if isinstance(rows,list):
            for row in rows:
                if isinstance(row,dict) and 'seed' in row:seen.update(row.get(k) for k in fields)
    records={}
    for part in ('test','matched'):
        d=np.load(OUT/(part+'_predictions.npz'))
        r=read(OUT/(part+'_report.json'))
        rows=read(OUT/(part+'.json'))
        y=d['target']
        assert len(rows)*8==len(y)==(288 if part=='test' else 144)
        for j,row in enumerate(rows):
            keys={row[k] for k in fields}
            assert not keys&seen
            seen.update(keys)
            with np.load(BASE/(row['name']+'.npz')) as z:
                assert str(z['digest'])==row['digest'] and str(z['window_hash'])==row['window_hash']
            with np.load(BASE/(row['name']+'_trip.npz')) as trip:
                assert np.allclose(y[8*j:8*j+8],trip['paths'][:,-1]-trip['poses'][-1],atol=1e-5)
            with np.load(BASE/(row['name']+'_radio.npz')) as radio:
                assert np.array_equal(radio['last'],np.arange(8)*2025+np.array([[399],[1099],[2024]]))
        with patch.object(ref.s,'OUT',OUT),patch.object(ref.s,'BASE',BASE):
            z=ref.s.blind(ref.s.data(part))
        base=ref.model(z)
        assert np.array_equal(d['ids'],base['ids'])
        assert np.array_equal(d['q'][:,1:],base['ids'][:,1:])
        assert np.allclose(d['single'],base['single'])
        assert np.allclose(ref.area(d['sector']),ref.area(base['base']))
        i=np.arange(len(y));donor=d['donor']
        assert np.array_equal(np.sort(donor),i) and (donor!=i).all() and (donor//8==i//8).all()
        result={k:scores(d,rows,r,k) for k in ('T24_single','T28')}
        records[part]=result
    print(records)
    (OUT/'checks.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':
    torch.set_num_threads(2);check()
