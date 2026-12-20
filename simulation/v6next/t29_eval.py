"""Independent blind predictions then paired scoring. One frozen sector per walk."""
from pathlib import Path
from unittest.mock import patch
import hashlib
from t29_policy import *
import t28_eval as prev
from t26_fit import registered,encode,s
from t17_eval import compare
from t25_policy import covered

def hashes():
    root=Path(__file__).resolve().parents[2]
    locked=prev.hashes()
    assert locked==t.w.read(prev.OUT/'lock.json')
    files=list(Path(__file__).parent.glob('t29_*.py'))
    files+=[root/'models'/k for k in ('sector_correction.py','dual_funnel.py')]
    files+=[OUT/k for k in ('PLAN.md','choice.json','weights.pt')]+list(OUT.glob('fold*.npz'))
    return dict(locked,**{p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files})

def apply(d):
    sig=signals(d,infer(d))
    j=choose(d,sig,t.w.read(OUT/'choice.json')['policy'])
    i=np.arange(len(j))
    point=d['points'][i,j]
    original=d['points'][:,0]
    assert d['allowed'][i,j].all()
    for a in (point,original):
        assert covered(d['sector'],a).all()
        assert all(contains(dict(zip(('direction','width_deg','near','far'),f)),np.zeros(2),u) for f,u in zip(d['sector'],a))
    assert (np.linalg.norm(point[:,None]-XY[d['ids'][:,1:]],axis=2)>.59).all()
    assert (sig['joint'][i,j][j!=0]>0).all()
    return dict(ids=d['ids'],sector=d['sector'],point=point,index=j,expected_gain=sig['joint'][i,j])

@torch.no_grad()
def model(z,fixed=None):
    assert not {'target','ok','connected'}&set(z)
    scan=registered(z['scan'],z['tx'][:,-1:]-z['tx'])
    x,ids,_=encode(tf.t19(z),scan)
    p=predict(x)
    if fixed is None:return apply(inputs(x,ids,p))
    # Counterfactual correction only. Keep the unshuffled T24 points and T26 sector.
    ids=torch.tensor(fixed['ids'])
    points,allowed=geometry(ids,fixed['sector'])
    feat=make_features(spatial_input(x,torch.tensor(p).float()),G,torch.tensor(points).float(),G[ids[:,1:]])
    return apply(dict(ids=fixed['ids'],sector=fixed['sector'],points=points,allowed=allowed,feat=feat))

def assess(d,y,ok,maps,swap=None,fixed=None):
    n=len(y);i=np.arange(n)
    ix=(np.random.default_rng(2929).integers(n//8,size=(5000,n//8,1))*8+np.arange(8)).reshape(5000,n)
    def delta(a,b):return {k:compare(a[k],b[k],ix,k) for k in a}
    def scores(v,original=False):
        ids=v['ids']
        pt=XY[ids[:,0]].astype(float) if original else v['point']
        valid=check_points(maps,pt)
        if original:assert np.array_equal(valid,ok[i,ids[:,0]])
        return dict(**point_metrics(ids,pt,y,ok,valid),funnel=covered(v['sector'],y))
    a=scores(d);b=scores(d,True)
    assert np.array_equal(a['funnel'],b['funnel'])
    changes={k:[int((a[k]&~b[k]).sum()),int((b[k]&~a[k]).sum())] for k in ('valid_hit','first','any3','valid','over6')}
    out=dict(walks=n,buildings=n//8,T24_single=stats(b),T29=stats(a),delta=delta(a,b),
             changes=changes,moved=int((d['index']!=0).sum()),area=float(area(d['sector']).mean()),
             inside=int(covered(d['sector'],d['point']).sum()))
    if swap is not None:
        alt=scores(swap);control=scores(fixed)
        out.update(swap=stats(alt),radio_delta=delta(a,alt),correction_delta=delta(a,control))
    return out

@torch.no_grad()
def lock():
    assert not (OUT/'lock.json').exists()
    records=tf.load_split('val')
    z={k:torch.cat([a['z']['moving_causal'][k] for a in records]) for k in records[0]['z']['moving_causal']}
    d=model(z)
    control=prev.ref.model(z)
    assert np.array_equal(d['ids'],control['ids'])
    assert np.allclose(d['sector'],control['single'],atol=2e-6)
    v=development('val')
    result=assess(d,v['y'],v['ok'],truth_maps(tf.BASE,t.w.read(tf.OUT/'val.json')))
    for k,val in t.w.read(OUT/'choice.json')['metrics'].items():assert np.isclose(val,result['T29'][k]),k
    print(result['T29'],result['changes'])
    h=hashes()
    save('val_report.json',result);save('lock.json',h)

@torch.no_grad()
def run(part):
    assert part in ('test','matched') and hashes()==t.w.read(OUT/'lock.json')
    assert not (OUT/(part+'_report.json')).exists()
    rows=t.w.read(OUT/(part+'.json'))
    assert t.w.read(OUT/('audit_'+part+'.json'))['walks']==8*len(rows)
    with patch.object(s,'BASE',BASE),patch.object(s,'OUT',OUT):
        obs=s.data(part)
    z=s.blind(obs)
    d=model(z)
    i=torch.arange(len(z['scan']))
    donor=i^1 if part=='matched' else i//8*8+(i+6)%8
    alt=dict(z)
    for k in ('radio','feat'):alt[k]=z[k][donor]
    swap=model(alt);fixed=model(alt,d)
    y=obs['target'][:,-1].numpy().astype(float);ok=obs['ok'].numpy()
    assert len(y)==8*len(rows)
    maps=truth_maps(BASE,rows)
    out=assess(d,y,ok,maps,swap,fixed)
    out['sizes']={}
    size=np.repeat([r['size'] for r in rows],8)
    for v in np.unique(size):
        select=size==v
        a=assess({k:u[select] for k,u in d.items()},y[select],ok[select],[m for m,r in zip(maps,rows) if r['size']==v])
        out['sizes'][str(v)]={k:a[k] for k in ('T24_single','T29')}
    delta=out['delta']
    gate=min(delta[k][0] for k in ('valid_hit','valid','first','any3'))>=0 and delta['over6'][0]<=0
    if part=='test':
        gate=gate and delta['valid_hit'][0]>=.02 and delta['valid_hit'][1]>0 and max(delta[k][0] for k in ('median','p90'))<=0
    out['passed']=bool(gate)
    np.savez_compressed(OUT/(part+'_predictions.npz'),target=y,ok=ok,donor=donor.numpy(),size=size,**d,
                        fixed_point=fixed['point'],**{'swap_'+k:v for k,v in swap.items()})
    save(part+'_report.json',out)
    print(part,gate,out['T24_single'],out['T29'],delta)
if __name__=='__main__':
    torch.set_num_threads(3)
    if sys.argv[1]=='lock':lock()
    else:run(sys.argv[1])
