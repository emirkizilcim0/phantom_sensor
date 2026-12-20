"""Blind wide comparison, with frozen proposals and shuffled-radio ablations."""
from unittest.mock import patch
import hashlib
from t30_policy import *
import t29_eval as prev
from t26_fit import registered,encode,s
from t17_eval import compare
from models.funnel import contains
from t25_policy import area

def hashes():
    root=Path(__file__).resolve().parents[2]
    locked=prev.hashes()
    assert locked==t.w.read(prev.OUT/'lock.json')
    files=list(Path(__file__).parent.glob('t30_*.py'))+[root/'models/wide_selector.py']
    files+=[OUT/k for k in ('PLAN.md','DEVELOPMENT.md','choice.json','selected.json','scan.pt','full.pt')]
    return dict(locked,**{p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files})

def verify(ids,q,fs):
    old,pt=XY[ids[:,0]].astype(float),XY[q[:,0]].astype(float)
    shift=np.linalg.norm(pt-old,axis=1)
    assert ((shift==0)|(shift>=2.4)).all()
    assert (np.diff(np.sort(q),axis=1)>0).all()
    for x in (old,pt):
        assert covered(fs,x).all()
        assert all(contains(dict(zip(('direction','width_deg','near','far'),a)),np.zeros(2),u) for a,u in zip(fs,x))

@torch.no_grad()
def model(z,fixed=None):
    assert not {'target','ok','connected'}&set(z)
    scan=registered(z['scan'],z['tx'][:,-1:]-z['tx'])
    x,ids,_=encode(tf.t19(z),scan)
    d=inputs(x,ids,predict(x),fixed)
    cfg=t.w.read(OUT/'selected.json')
    answer=dict(ids=d['ids'],sector=d['sector'],options=d['allowed'].sum(1)-1)
    for k in ('full','scan'):
        q,gain=choose(d,signals(infer(d,k)),cfg[k]['policy'])
        verify(d['ids'],q,d['sector'])
        answer[k]=q
        if k=='full':answer['gain']=gain
    # Same switched missions, closest admissible distant candidate to the robot.
    distances=np.linalg.norm(XY[d['candidates']],axis=-1)
    distances[~d['allowed']]=np.inf
    moved=answer['full'][:,0]!=answer['ids'][:,0]
    distances[moved,0]=np.inf
    first=np.where(moved,d['candidates'][np.arange(len(ids)),distances.argmin(1)],d['ids'][:,0])
    answer['central']=reorder(d['ids'],first)
    verify(d['ids'],answer['central'],d['sector'])
    return answer

def assess(d,y,ok,swap=None,fixed=None):
    n=len(y)
    ix=(np.random.default_rng(3030).integers(n//8,size=(5000,n//8,1))*8+np.arange(8)).reshape(5000,n)
    def compute(v,k):
        return dict(**scores(v[k],y,ok),funnel=covered(v['sector'],y))
    def diff(a,b):
        return {k:compare(a[k],b[k],ix,k) for k in a}
    a=compute(d,'full');b=compute(d,'ids')
    moved=d['full'][:,0]!=d['ids'][:,0]
    dist=np.linalg.norm(XY[d['full'][:,0]].astype(float)-XY[d['ids'][:,0]].astype(float),axis=-1)
    gain=(b['over6'].astype(int)-a['over6'].astype(int)).reshape(-1,8).sum(1)
    changes={k:[int((a[k]&~b[k]).sum()),int((b[k]&~a[k]).sum())] for k in ('valid_hit','first','any3','valid','over6')}
    out=dict(walks=n,buildings=n//8,T24_single=stats(b),T30=stats(a),delta=diff(a,b),
             changes=changes,moved=int(moved.sum()),area=float(area(d['sector']).mean()),
             switch_median=float(np.median(dist[moved])) if moved.any() else None,
             no_alternate=int((d['options']==0).sum()),rooms_improved=int((gain>0).sum()),rooms_worse=int((gain<0).sum()),
             switched_rooms=int(moved.reshape(-1,8).any(1).sum()),net_excluding_best=int(gain.sum()-gain.max()))
    for k in ('scan','central'):
        other=compute(d,k)
        out[k]=stats(other)
        out[k+'_delta']=diff(a,other)
        out[k+'_moves']=int((d[k][:,0]!=d['ids'][:,0]).sum())
    if swap is not None:
        assert np.array_equal(d['scan'],fixed['scan'])
        for k,v in [('radio',swap),('selector',fixed)]:
            alt=compute(v,'full')
            out[k+'_swap']=stats(alt)
            out[k+'_delta']=diff(a,alt)
    return out

@torch.no_grad()
def lock():
    assert not (OUT/'lock.json').exists()
    records=tf.load_split('val')
    z={k:torch.cat([a['z']['moving_causal'][k] for a in records]) for k in records[0]['z']['moving_causal']}
    d=model(z)
    control=prev.prev.ref.model(z)
    assert np.array_equal(d['ids'],control['ids'])
    assert np.allclose(d['sector'],control['single'],atol=2e-6)
    v=development('val')
    result=assess(d,v['y'],v['ok'])
    for k,val in t.w.read(OUT/'selected.json')['full']['validation'].items():
        assert np.isclose(val,result['T30'][k]),k
    print(result['T30'],result['changes'])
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
    out=assess(d,y,ok,swap,fixed)
    out['sizes']={}
    size=np.repeat([r['size'] for r in rows],8)
    for v in np.unique(size):
        select=size==v
        a=assess({k:u[select] for k,u in d.items()},y[select],ok[select])
        out['sizes'][str(v)]={k:a[k] for k in ('T24_single','T30')}
    delta=out['delta']
    gate=min(delta[k][0] for k in ('valid_hit','first','any3'))>=0 and delta['over6'][0]<=0
    if part=='test':
        gate=gate and delta['valid'][0]>=0 and delta['over6'][0]<=-.02 and delta['over6'][2]<0 and max(delta[k][0] for k in ('median','p90'))<=0
    out['passed']=bool(gate)
    np.savez_compressed(OUT/(part+'_predictions.npz'),target=y,ok=ok,donor=donor.numpy(),size=size,**d,
                        fixed_full=fixed['full'],**{'swap_'+k:v for k,v in swap.items()})
    save(part+'_report.json',out)
    print(part,gate,out['T24_single'],out['T30'],delta)
if __name__=='__main__':
    torch.set_num_threads(3)
    if sys.argv[1]=='lock':lock()
    else:run(sys.argv[1])
