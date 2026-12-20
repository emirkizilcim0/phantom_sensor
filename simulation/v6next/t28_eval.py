"""Freeze the end-to-end prediction path before reading fresh outcomes."""
from pathlib import Path
from unittest.mock import patch
import hashlib
from t28_final import *
from t17_eval import compare
from models.funnel import contains

def hashes():
    root=Path(__file__).resolve().parents[2]
    locked=ref.hashes()
    assert locked==t.w.read(ref.OUT/'lock.json')
    files=list(Path(__file__).parent.glob('t28_*.py'))+[root/'models/unified_sector.py']
    files+=[OUT/k for k in ('PLAN.md','choice.json','final.json','weights.pt','micro.pt')]
    return dict(locked,**{p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files})

@torch.no_grad()
def model(z):
    assert not {'target','ok','connected'}&set(z)
    scan=registered(z['scan'],z['tx'][:,-1:]-z['tx'])
    x,ids,_=encode(tf.t19(z),scan)
    p=predict(x)
    a=ref.funnels(p,x,ids)
    q,sector=decode(spatial_input(x,torch.tensor(p).float()),p,ids)
    pt,confidence=refine(local_candidates(scan,q,sector),t.w.read(OUT/'final.json')['policy'])
    assert covered(sector,pt).all()
    assert all(contains(dict(zip(('direction','width_deg','near','far'),f)),np.zeros(2),u) for f,u in zip(sector,pt))
    assert (area(sector)<=area(a['base'])+1e-8).all()
    assert torch.equal(q[:,1:],ids[:,1:])
    assert (np.linalg.norm(pt[:,None]-XY[q[:,1:].numpy()],axis=2)>.59).all()
    return dict(ids=ids.numpy(),q=q.numpy(),point=pt,sector=sector,confidence=confidence,**a)

def assess(d,y,ok,maps,swap=None):
    n=len(y)
    i=np.arange(n)
    ix=(np.random.default_rng(2828).integers(n//8,size=(5000,n//8,1))*8+np.arange(8)).reshape(5000,n)
    def diff_metrics(a,b):
        return {k:compare(a[k],b[k],ix,k) for k in a}
    def new_metrics(pred):
        v=check_points(maps,pred['point'])
        return dict(**point_metrics(pred['q'],pred['point'],y,ok,v),funnel=covered(pred['sector'],y))
    ids=d['ids']
    old=XY[ids[:,0]].astype(float)
    valid=ok[i,ids[:,0]]
    assert np.array_equal(valid,check_points(maps,old))
    baseline=dict(**point_metrics(ids,old,y,ok,valid),funnel=covered(d['single'],y))
    model=new_metrics(d)
    diff=diff_metrics(model,baseline)
    out=dict(walks=n,buildings=n//8,T24_single=stats(baseline),T28=stats(model),delta=diff,
             base_coverage=float(covered(d['base'],y).mean()),
             split_coverage=float((covered(d['primary'],y)|covered(d['secondary'],y)).mean()),
             area=float(area(d['sector']).mean()),inside=int(covered(d['sector'],d['point']).sum()),
             moved=int((np.linalg.norm(old-d['point'],axis=1)>1.e-6).sum()),
             corrected=int((~valid&model['valid']).sum()),lost=int((valid&~model['valid']).sum()))
    if swap is not None:
        alt=new_metrics(swap)
        out.update(swap=stats(alt),radio_delta=diff_metrics(model,alt))
    return out

@torch.no_grad()
def lock():
    assert not (OUT/'lock.json').exists()
    records=tf.load_split('val')
    z={k:torch.cat([a['z']['moving_causal'][k] for a in records]) for k in records[0]['z']['moving_causal']}
    d=model(z)
    _,ids,y,ok,_,_=data('val')
    assert np.array_equal(d['ids'],ids.numpy())
    result=assess(d,y.numpy().astype(float),ok.numpy(),truth_maps(tf.BASE,t.w.read(tf.OUT/'val.json')))
    for k,v in t.w.read(OUT/'final.json')['scores'].items():assert np.isclose(v,result['T28'][k]),k
    print(result['T28'])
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
    swap=model(alt)
    y=obs['target'][:,-1].numpy().astype(float);ok=obs['ok'].numpy()
    assert len(y)==8*len(rows)
    maps=truth_maps(BASE,rows)
    out=assess(d,y,ok,maps,swap)
    out['sizes']={}
    size=np.repeat([r['size'] for r in rows],8)
    for v in np.unique(size):
        select=size==v
        a=assess({k:u[select] for k,u in d.items()},y[select],ok[select],[m for m,r in zip(maps,rows) if r['size']==v])
        out['sizes'][str(v)]={k:a[k] for k in ('T24_single','T28')}
    delta=out['delta']
    gate=min(delta[k][0] for k in ('valid','first','funnel'))>=0
    if part=='test':
        gate=gate and delta['valid'][0]>=.03 and delta['valid'][1]>0 and delta['any3'][0]>=0 and max(delta[k][0] for k in ('median','p90','over6'))<=0
    out['passed']=bool(gate)
    np.savez_compressed(OUT/(part+'_predictions.npz'),target=y,ok=ok,donor=donor.numpy(),size=size,**d,
                        **{'swap_'+k:v for k,v in swap.items()})
    save(part+'_report.json',out)
    print(part,gate,out['T24_single'],out['T28'],delta)
if __name__=='__main__':
    torch.set_num_threads(3)
    if sys.argv[1]=='lock':lock()
    else:run(sys.argv[1])
