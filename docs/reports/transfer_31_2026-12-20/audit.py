"""Independently recompute timing, clearance, containment and action effects."""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'simulation/v6next'))
import t26_eval as ref
from t31_features import observed,OUT,BASE
from models.funnel import contains
def read(p):return json.loads(p.read_text())

def hit(fs,pts):
    return np.array([contains(dict(zip(('direction','width_deg','near','far'),f)),np.zeros(2),p)
                     for f,p in zip(fs,pts)])

def ids_used():
    seen=set()
    for path in OUT.parent.glob('transfer_*/*.json'):
        if path.parent==OUT:continue
        try:rows=read(path)
        except (ValueError,UnicodeError):continue
        if isinstance(rows,list):
            for row in rows:
                if isinstance(row,dict) and 'seed' in row:
                    seen.update(row.get(k) for k in ('seed','digest','window_hash'))
    return seen

def norm(x):return np.linalg.norm(x,axis=-1)

def clearance(z):
    j,i=np.floor((ref.XY+z['s']-z['origin'])/z['res']).astype(int).T
    h,w=z['clear'].shape
    valid=(i>=0)&(i<h)&(j>=0)&(j<w)
    valid[valid]=z['clear'][i[valid],j[valid]]>.30
    return valid

def bearing(q):
    v=np.diff(q[:,2023:2026],axis=1)
    cos=(v[:,0]*v[:,1]).sum(-1)/norm(v[:,0])/norm(v[:,1])
    return np.rad2deg(np.arccos(cos.clip(-1,1)))

@torch.no_grad()
def check(part,seen,logs):
    rows=read(OUT/(part+'.json'))
    r=read(OUT/(part+'_report.json'))
    with np.load(OUT/(part+'_predictions.npz')) as pred:d=dict(pred)
    n=len(d['now']);ii=np.arange(n)
    assert len(rows)*8==n==(288 if part=='test' else 144)
    assert np.array_equal(ref.XY,d['xy'])
    turns=[]
    for j,row in enumerate(rows):
        fields={row[k] for k in ('seed','digest','window_hash')}
        assert not fields&seen
        seen.update(fields)
        name=row['name'];idx=slice(j*8,j*8+8)
        with np.load(BASE/(name+'.npz')) as z,np.load(BASE/(name+'_trip.npz')) as a,np.load(BASE/(name+'_radio.npz')) as x:
            assert str(z['digest'])==row['digest'] and str(z['window_hash'])==row['window_hash']
            assert np.all(d['ok'][idx]==clearance(z))
            assert np.array_equal(x['positions'],a['poses'][[0,1,2,2]])
            assert np.array_equal(x['last'],np.array([399,1099,2024,2424])[:,None]+2425*np.arange(8))
            assert np.array_equal(x['listens'],np.arange(4))
            q=a['paths'];turns.extend(bearing(q))
            assert np.allclose(d['now'][idx],q[:,2024]-a['poses'][2])
            assert np.allclose(d['end'][idx],q[:,2424]-a['poses'][2])
            if part=='matched':
                v=q[:,-50:]-a['poses'][2]
                assert ((v[::2]*v[1::2]).sum(-1)<=0).all()
                for center in (a['poses'][2],a['tx']):
                    dist=norm(q[:,-50:]-center)
                    assert np.max(abs(dist[::2]-dist[1::2]))<=.5
    z,_=observed(part)
    baseline=ref.model(z)
    assert np.array_equal(baseline['ids'],d['keep_ids'])
    assert np.allclose(baseline['single'],d['keep_fs'],atol=2e-6)
    take=d['take'];donor=d['donor']
    assert np.array_equal(np.sort(donor),ii) and np.all(donor!=ii) and np.all(donor//8==ii//8)
    assert np.array_equal(take,d['score']>read(OUT/'policy.json')['selection']['threshold'])
    assert int(take.sum())==r['listens']
    scores={};errors={}
    now=hit(d['keep_fs'],d['now'])
    m=d['risk'][~now,None]-d['risk'][now][None,:]
    assert np.isclose((m>0).mean()+.5*(m==0).mean(),r['detector']['auc'])
    for key,metrics in r['metrics'].items():
        ids=d[key+'_ids'];fs=d[key+'_fs']
        loc=ref.XY[ids].astype(float)
        assert hit(fs,loc[:,0]).all()
        assert np.allclose(ref.area(fs),ref.area(d['keep_fs']))
        delta=norm(loc-d['end'][:,None]);e=delta[:,0]
        ok=d['ok'][ii[:,None],ids]
        inside=hit(fs,d['end'])
        scores[key]=inside;errors[key]=e
        stats=dict(median=np.median(e),p90=np.percentile(e,90),funnel=inside.mean(),first=(e<2).mean(),
                   over6=(e>6).mean(),valid=ok[:,0].mean(),within1=(e<1).mean(),any3=(delta.min(1)<2).mean(),
                   valid_hit=((e<2)&ok[:,0]).mean(),clear_hit=((delta<2)&ok).any(1).mean())
        for k,v in stats.items():assert np.isclose(metrics[k],v),(key,k,metrics[k],v)
    yes,no,policy,keep=[scores[k] for k in ('always','skip','policy','keep')]
    assert np.array_equal(policy,np.where(take,yes,no))
    assert np.isclose(r['random_coverage'],take.mean()*yes.mean()+(1-take.mean())*no.mean())
    rescue=yes&~no;harm=no&~yes
    for j in ii:
        logs.append(dict(split=part,name=rows[j//8]['name'],walk=int(j%8),risk=d['risk'][j],current_hit=int(now[j]),
                         listen_score=d['score'][j],listen=int(take[j]),shift_m=norm(d['end'][j]-d['now'][j]),
                         **{k:int(v[j]) for k,v in scores.items()},keep_m=errors['keep'][j],policy_m=errors['policy'][j]))
    total=lambda a:int(a.sum())
    return dict(initial=total(now),initial_misses=total(~now),miss_became_hit_without_change=total(~now&keep),
                hit_became_miss_without_change=total(now&~keep),miss_to_policy_hit=total(~now&policy),
                rescued_opportunities=total(rescue),harm_opportunities=total(harm),
                selected_rescue=total(rescue&take),selected_harm=total(harm&take),
                clairvoyant_50pct=(total(no)+min(n//2,total(rescue)))/n,
                moved_point=total(d['policy_ids'][:,0]!=d['keep_ids'][:,0]),
                changed_sector=total((abs(d['policy_fs']-d['keep_fs'])>1e-5).any(1)),
                displacement=np.percentile(norm(d['end']-d['now']),[50,90]).tolist(),turns_over_45=total(np.array(turns)>45),
                hits={k:total(v) for k,v in scores.items()},large={k:total(e>6) for k,e in errors.items()})

if __name__=='__main__':
    torch.set_num_threads(3)
    for path,h in read(OUT/'lock.json').items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==h
    seen=ids_used();logs=[]
    records={part:check(part,seen,logs) for part in ('test','matched')}
    for part in ('train','val'):
        turns=[]
        for row in read(OUT/(part+'.json')):
            with np.load(BASE/(row['name']+'_trip.npz')) as a:turns.extend(bearing(a['paths']))
        records[part]=dict(turns_over_45=int((np.array(turns)>45).sum()),walks=len(turns))
    with (OUT/'walks.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(logs[0]));w.writeheader();w.writerows(logs)
    print(records)
    (OUT/'checks.json').write_text(json.dumps(records,indent=2))
