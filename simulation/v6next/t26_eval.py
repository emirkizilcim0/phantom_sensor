"""Transfer 26. Lock choices and compare all sectors on identical held-out walks."""
from pathlib import Path
from unittest.mock import patch
import sys,hashlib
from t26_sectors import *
from t17_eval import compare
from t25_eval import metrics,stats
from models.funnel import contains

def hashes():
    root=Path(__file__).resolve().parents[2]
    assert prev.lock()==t.w.read(prev.OUT/'lock.json')
    files=list(Path(__file__).parent.glob('t26_*.py'))
    files+=[Path(__file__).with_name(k+'.py') for k in ('t25_fit','t25_policy','t25_eval','t24_eval','t17_eval','t17_fit','t15_fit')]
    files+=[root/'models'/k for k in ('split_funnel.py','funnel.py','walk_sensing.py')]
    files+=[OUT/k for k in ('PLAN.md','weights.pt','training.json')]
    return dict(prev.lock(),**{p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files})

def model(z):
    assert not set(z)&{'target','ok','connected'}
    scan=registered(z['scan'],z['tx'][:,-1:]-z['tx'])
    x,ids,_=encode(tf.t19(z),scan)
    p=predict(x)
    return dict(ids=ids.numpy(),posterior=p,**funnels(p,x,ids))

def indicators(a,y):
    results={}
    for k in ('base','single','primary','secondary','ring'):
        f=a[k]
        mask=covered(f,y)
        assert np.array_equal(mask,[contains(dict(zip(('direction','width_deg','near','far'),row)),np.zeros(2),pt) for row,pt in zip(f,y)])
        results[k]=mask
    assert not (results['primary']&results['secondary']).any()
    results['split']=results['primary']|results['secondary']
    return results

def report(a,y,ok,swap=None):
    n=len(y)//8
    masks=indicators(a,y)
    if swap is not None:masks['swapped']=indicators(swap,y)['split']
    rng=np.random.default_rng(2600)
    ix=(rng.integers(n,size=(5000,n,1))*8+np.arange(8)).reshape(5000,-1)
    diffs={k:compare(masks['split'],v,ix,'coverage') for k,v in masks.items() if k!='split'}
    delta=diffs['base']
    count={k:int(v.sum()) for k,v in masks.items()}
    transitions={k:[int((v&~masks['split']).sum()),int((~v&masks['split']).sum())] for k,v in masks.items()}
    sectors={}
    for k in ('base','single','primary','secondary','ring'):
        f=a[k]
        sectors[k]=dict(area=area(f).mean(),width=f[:,1].mean(),near=f[:,2].mean(),far=f[:,3].mean())
    max_excess=float((area(a['primary'])+area(a['secondary'])-area(a['base'])).max())
    assert max_excess<1e-9
    scores=stats(metrics(a['ids'],y,ok))
    bearing=polar(y)[0]
    angular={k:diff(a[k][:,0],bearing)<=np.deg2rad(a[k][:,1]/2) for k in ('primary','secondary')}
    misses=int((~(angular['primary']|angular['secondary'])).sum())
    return dict(walks=len(y),counts=count,sectors=sectors,delta=diffs,lost_gained=transitions,
                center_metrics=scores,angular_misses=misses,max_excess=max_excess,
                primary_criteria=bool(delta[0]>=.05 and delta[1]>0 and diffs['single'][0]>0))

@torch.no_grad()
def validate():
    assert not (OUT/'lock.json').exists()
    check()
    rows=tf.load_split('val')
    z={k:torch.cat([q['z']['moving_causal'][k] for q in rows]) for k in rows[0]['z']['moving_causal']}
    a=model(z)
    x,ids,_,y,ok,hard=dev('val')
    assert np.array_equal(a['ids'],ids.numpy())
    assert np.allclose(a['posterior'],predict(x),atol=1e-6)
    r=report(a,y.numpy(),ok.numpy())
    save('val_report.json',r)
    print(r['counts'],r['sectors'],flush=True)
    save('lock.json',hashes())

@torch.no_grad()
def run(part):
    assert part in ('test','matched') and hashes()==t.w.read(OUT/'lock.json')
    assert not (OUT/(part+'_report.json')).exists()
    with patch.object(s,'OUT',OUT),patch.object(s,'BASE',BASE):
        data=s.data(part)
    z=s.blind(data)
    a=model(z)
    print(part,'intact predictions ready',flush=True)
    j=torch.arange(len(z['scan']))
    donor=j^1 if part=='matched' else (j//8)*8+(j+6)%8
    altered=dict(z)
    for k in ('radio','feat'):altered[k]=z[k][donor]
    swap=model(altered)
    assert np.allclose(np.sort(area(a['base']).reshape(-1,8)),np.sort(area(swap['base']).reshape(-1,8)),atol=1e-5)
    y=data['target'][:,-1].numpy().astype(float)
    ok=data['ok'].numpy()
    r=report(a,y,ok,swap)
    sizes=np.repeat([v['size'] for v in t.w.read(OUT/(part+'.json'))],8)
    r['by_size']={str(size):{k:int(mask[sizes==size].sum()) for k,mask in indicators(a,y).items()} for size in np.unique(sizes)}
    np.savez_compressed(OUT/(part+'_predictions.npz'),target=y,ok=ok,size=sizes,donor=donor.numpy(),**a,
                        **{'swap_'+k:v for k,v in swap.items()})
    save(part+'_report.json',r)
    print(r['counts'],r['delta'],flush=True)

if __name__=='__main__':
    torch.set_num_threads(3)
    if sys.argv[1]=='lock':validate()
    else:run(sys.argv[1])
