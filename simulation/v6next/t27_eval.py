"""Locked comparison on fresh buildings without changing the search area."""
from t27_refine import *
from pathlib import Path
from unittest.mock import patch
import hashlib
from t26_fit import tf,s,registered,encode
from t17_eval import compare
from t25_eval import metrics,stats

def hashes():
    root=Path(__file__).resolve().parents[2]
    assert prior.hashes()==t.w.read(prior.OUT/'lock.json')
    files=list(Path(__file__).parent.glob('t27_*.py'))+[root/'models/sector_priority.py']
    files+=[OUT/k for k in ('weights.pt','choice.json','PLAN.md','refine.json','risk.pt','PROTOCOL.md')]
    files+=list(OUT.glob('oof_*.npz'))
    return dict(prior.hashes(),**{p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files})

def model(z):
    assert not {'target','ok','connected'}&set(z)
    scan=registered(z['scan'],z['tx'][:,-1:]-z['tx'])
    x,ids,_=encode(tf.t19(z),scan)
    p=predict(x)
    a=funnels(p,x,ids)
    fs=np.stack([a['primary'],a['secondary']],1)
    f=inputs(x,ids,p,fs)
    pred=infer(f)
    pick,firstpass=choices(ids,pred,f[2],t.w.read(OUT/'choice.json')['policy'])
    cfg=t.w.read(OUT/'refine.json')['center_policy']
    q=rerank(ids,local(location_features(p,x),ids),cfg) if cfg else firstpass
    assert torch.equal(q.sort(1).values,ids.sort(1).values)
    return dict(T26=ids.numpy(),T27=q.numpy(),sectors=fs,pick=pick,probs=pred[0].numpy(),
                mass=f[0][:,:,5].argmax(1).numpy(),larger=f[0][:,:,3].argmax(1).numpy())

def assess(d,y,ok,swap=None):
    n=len(y)
    idx=(np.random.default_rng(2727).integers(n//8,size=(5000,n//8,1))*8+np.arange(8)).reshape(5000,n)
    def compare_to(a,b):return {k:compare(v,b[k],idx,k) for k,v in a.items()}
    def sector_metrics(data,j):
        fs=data['sectors']
        i=np.arange(n)
        chosen=fs[i,j]
        hit=covered(chosen,y);other=covered(fs[i,1-j],y)
        assert not (hit&other).any()
        return dict(hit=hit,union=hit|other,area=area(chosen))
    sector={k:sector_metrics(d,d[k]) for k in ('pick','larger','mass')}
    sector['base']=sector_metrics(d,np.zeros(n,int))
    assert np.array_equal(sector['pick']['union'],sector['base']['union'])
    center={k:metrics(d[k],y,ok) for k in ('T26','T27')}
    if swap is not None:
        sector['swap']=sector_metrics(swap,swap['pick'])
        center['swap']=metrics(swap['T27'],y,ok)
    diff={k:compare_to(sector['pick'],v) for k,v in sector.items() if k!='pick'}
    cd={k:compare_to(center['T27'],v) for k,v in center.items() if k!='T27'}
    ds=diff['base']['hit'];dc=cd['T26']
    pass_sector=(ds[0]>=.03 and ds[1]>0 and diff['larger']['hit'][0]>0)
    pass_center=(dc['over6'][0]<0 and max(dc['median'][0],dc['p90'][0])<=0 and
                 min(dc[k][0] for k in ('within1','first','valid','any3'))>=0 and
                 (dc['first'][1]>0 or dc['over6'][2]<0))
    chosen=d['sectors'][np.arange(n),d['pick']]
    point=XY[d['T27'][:,0]].astype(float)
    off=prior.diff(prior.polar(point)[0],chosen[:,0])
    r=np.linalg.norm(point,axis=1)
    consistent=((off<=np.deg2rad(chosen[:,1]/2)+1e-10)&(r>=chosen[:,2]-1e-10)&(r<=chosen[:,3]+1e-10))
    def count_change(x,y):return [int((x&~y).sum()),int((y&~x).sum())]
    return dict(walks=n,sector_pass=bool(pass_sector),center_pass=bool(pass_center),
                sector={k:stats(v) for k,v in sector.items()},sector_delta=diff,
                center={k:stats(v) for k,v in center.items()},center_delta=cd,
                sector_switch=int(d['pick'].sum()),consistent=int(consistent.sum()),
                center_switch=int((d['T26'][:,0]!=d['T27'][:,0]).sum()),
                sector_lost_gained=count_change(sector['base']['hit'],sector['pick']['hit']),
                hits_lost_gained=count_change(center['T26']['first'],center['T27']['first']),
                large_fixed_new=count_change(center['T26']['over6'],center['T27']['over6']))

@torch.no_grad()
def lock():
    assert not (OUT/'lock.json').exists()
    records=tf.load_split('val')
    z={k:torch.cat([a['z']['moving_causal'][k] for a in records]) for k in records[0]['z']['moving_causal']}
    d=model(z)
    _,ids,_,y,ok,_=dev('val')
    assert np.array_equal(ids.numpy(),d['T26'])
    ref=prior.model(z)
    assert np.array_equal(ref['ids'],d['T26'])
    assert np.allclose(d['sectors'],np.stack([ref['primary'],ref['secondary']],1))
    val=assess(d,y.numpy().astype(float),ok.numpy())
    selected=t.w.read(OUT/'refine.json')
    assert val['sector']['pick']['hit']*len(y)==selected['sector_hits']
    assert np.isclose(val['center_delta']['T26']['first'][0],selected['gain'][0])
    print(val['sector'],val['sector_switch'],val['center_switch'])
    save('val_report.json',val);save('lock.json',hashes())

@torch.no_grad()
def run(part):
    assert part in ('test','matched') and hashes()==t.w.read(OUT/'lock.json')
    assert not (OUT/(part+'_report.json')).exists()
    with patch.object(s,'BASE',BASE),patch.object(s,'OUT',OUT):
        data=s.data(part)
    z=s.blind(data)
    d=model(z)
    i=torch.arange(len(z['scan']))
    donor=i^1 if part=='matched' else (i//8)*8+(i+6)%8
    alt=dict(z)
    for k in ('feat','radio'):alt[k]=z[k][donor]
    swap=model(alt)
    y=data['target'][:,-1].numpy().astype(float);ok=data['ok'].numpy()
    report=assess(d,y,ok,swap)
    size=np.repeat([r['size'] for r in t.w.read(OUT/(part+'.json'))],8)
    report['sizes']={}
    for v in np.unique(size):
        k=size==v
        summary=assess({key:b[k] for key,b in d.items()},y[k],ok[k])
        report['sizes'][str(v)]={key:summary[key] for key in ('sector','center')}
    np.savez_compressed(OUT/(part+'_predictions.npz'),target=y,ok=ok,donor=donor.numpy(),size=size,**d,
                        **{'swap_'+k:v for k,v in swap.items()})
    save(part+'_report.json',report)
    print(part,report['sector_pass'],report['center_pass'],report['sector'],report['center'])
if __name__=='__main__':
    torch.set_num_threads(2)
    if sys.argv[1]=='lock':lock()
    else:run(sys.argv[1])
