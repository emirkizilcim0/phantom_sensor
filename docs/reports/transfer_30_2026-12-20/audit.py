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
OUT=ref.OUT.parent/'transfer_30'
BASE=ref.BASE.parent/'transfer_30'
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

def opportunity(d,rows):
    """Post-scoring grid diagnostic with oracle access to positions. No tuning."""
    n=len(d['ids'])
    first=ref.XY[d['ids'][:,0]].astype(float)
    pts=ref.XY.astype(float)
    d0=np.linalg.norm(first-d['target'],axis=-1)
    d1=np.linalg.norm(pts[d['full'][:,0]]-d['target'],axis=-1)
    dist=np.linalg.norm(pts[None]-d['target'][:,None],axis=-1)
    mask=ref.covered(np.repeat(d['sector'],len(pts),axis=0),np.tile(pts,(n,1))).reshape(n,-1)
    # Reproduce the runtime scalar boundary check from the edge amendment.
    for j,f in enumerate(d['sector']):
        cells=np.flatnonzero(mask[j])
        mask[j,cells]=inside(np.repeat(f[None,:],len(cells),axis=0),pts[cells])
    shift=np.linalg.norm(first[:,None]-pts[None],axis=-1)
    wide=mask&(shift>=2.4)
    assert np.array_equal(wide.sum(1),d['options'])
    assert np.array_equal(d['ids'][:,0]!=d['full'][:,0],d['gain']>0)
    for key in ('full','scan','central','fixed_full'):
        q=d[key]
        assert np.all(np.diff(np.sort(q),axis=1)>0)
        assert inside(d['sector'],pts[q[:,0]]).all()
        for old,new in zip(d['ids'],q):
            if old[0]==new[0]:assert np.array_equal(old,new)
            else:
                assert np.linalg.norm(pts[new[0]]-pts[old[0]])>=2.4
                if new[0] in old:assert set(new)==set(old)
                assert set(new[1:])<=set(old)
    severe=d0>6
    rescue=severe&(d1<=6)
    harm=~severe&(d1>6)
    can=severe&(wide&(dist<=6)).any(1)
    clear=severe&(wide&(dist<=6)&d['ok']).any(1)
    precise=severe&(wide&(dist<2)&d['ok']).any(1)
    orig_hit=d0<2
    return dict(initial=int(severe.sum()),avoidable=int(can.sum()),avoidable_clear=int(clear.sum()),
                avoidable_clear_within2=int(precise.sum()),rescued=int(rescue.sum()),introduced=int(harm.sum()),
                rescued_to_within2=int((rescue&(d1<2)).sum()),
                lost_close_to_severe=int((orig_hit&harm).sum()),
                severe_outside_sector=int((~inside(d['sector'],d['target'])&severe).sum()),
                available_clear_hit=int((mask&(dist<2)&d['ok']).any(1).sum()),
                all_walks_with_wide_clear_hit=int((wide&(dist<2)&d['ok']).any(1).sum()))

def scores(d,rows,r,variant):
    new=variant=='T30'
    y=d['target']
    pred=ref.XY[d['ids']].astype(float)
    if new:pred=ref.XY[d['full']].astype(float)
    sector=d['sector']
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
        moved=d['ids'][:,0]!=d['full'][:,0]
        result['moved']=int(moved.sum())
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
        assert np.allclose(d['sector'],base['single'],atol=2e-6)
        assert inside(d['sector'],ref.XY[base['ids'][:,0]].astype(float)).all()
        assert np.allclose(ref.area(d['sector']),ref.area(base['base']))
        i=np.arange(len(y));donor=d['donor']
        assert np.array_equal(np.sort(donor),i) and (donor!=i).all() and (donor//8==i//8).all()
        result={k:scores(d,rows,r,k) for k in ('T24_single','T30')}
        result['opportunity']=opportunity(d,rows)
        assert result['opportunity']['rescued']-result['opportunity']['introduced']==result['T24_single']['large']-result['T30']['large']
        records[part]=result
    print(records)
    (OUT/'checks.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':
    torch.set_num_threads(2);check()
