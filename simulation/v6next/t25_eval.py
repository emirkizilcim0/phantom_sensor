"""Precommitted scoring and independent controls for Transfer 25."""
import sys,hashlib
from pathlib import Path
from unittest.mock import patch
from t25_compare import outputs,change
from t25_policy import *
from t25_fit import prev,encode,tf,s,BASE,registered
from t17_eval import stat,compare

def hashes():
    root=Path(__file__).resolve().parents[2]
    paths=list(Path(__file__).parent.glob('t25_*.py'))
    paths+=[root/'models'/f for f in ('bearing_fusion.py','walk_sensing.py','funnel.py')]
    paths+=[OUT/n for n in ('weights.pt','compare.pt','choice.json','final.json','PLAN.md','protocol.md')]
    paths+=[Path(__file__).with_name(n+'.py') for n in ('t24_eval','t17_fit','t15_fit','t17_eval')]
    assert prev.lock()==t.w.read(prev.OUT/'lock.json')
    return dict(prev.lock(),**{p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})

def load_cfg():return t.w.read(OUT/'final.json')

def model(z):
    assert not set(z)&{'target','ok','connected','hard'}
    scan=registered(z['scan'],z['tx'][:,-1:]-z['tx'])
    ref=tf.t19(z)
    x,ids,old=encode(ref,scan)
    o=infer(x)
    cfg=load_cfg()
    q,c=change(ids,outputs(x,ids,o),cfg['policy'])
    fs=reference(x,ids)
    small,wide=funnels(x,o,q,fs,cfg['funnel'])
    assert np.all(np.isfinite(small)) and np.all(np.isfinite(wide))
    for f in (small,wide):assert covered(f,XY[q[:,0].numpy()].astype(float)).all()
    return dict(T19=old.numpy(),T24=ids.numpy(),T25=q.numpy(),base=fs,tight=small,wide=wide,
                confidence=c.numpy(),accept=c.numpy()>=cfg['cut'])

def metrics(ids,y,ok):
    pts=XY[ids]
    err=np.linalg.norm(pts-y[:,None],axis=-1)
    e=err[:,0];gap=diff(polar(pts[:,0])[0],polar(y)[0])
    valid=ok[np.arange(len(ids))[:,None],ids]
    return dict(bearing=gap<=PI/4,wrong=gap>PI/2,first=e<2,within1=e<1,any3=err.min(1)<2,
                clear_hit=((err<2)&valid).any(1),valid=valid[:,0],median=e,p90=e,over6=e>6)

def funnel(f,y):
    hit=covered(f,y)
    # Cross-check using Pygame's continuous containment function.
    assert np.array_equal(hit,[contains(dict(zip(('direction','width_deg','near','far'),r)),np.zeros(2),p) for r,p in zip(f,y)])
    return dict(hit=hit,area=area(f),width=f[:,1],over180=f[:,1]>180)

def stats(a):return {k:float(stat(k,v)) for k,v in a.items()}
def assess(allp,y,ok):
    p=allp['intact']
    ids=p['T25']
    assert np.array_equal(np.sort(ids),np.sort(p['T24']))
    assert np.array_equal(np.sort(ids),np.sort(p['T19']))
    n=len(y)//8
    idx=(np.random.default_rng(2525).integers(n,size=(5000,n,1))*8+np.arange(8)).reshape(5000,-1)
    def delta(a,b):return {k:compare(v,b[k],idx,k) for k,v in a.items()}
    m={k:metrics(p[k],y,ok) for k in ('T19','T24','T25')}
    for key,a in allp.items():
        if key!='intact':m[key]=metrics(a['T25'],y,ok)
    df={k:delta(m['T25'],v) for k,v in m.items() if k!='T25'}
    d=df['T24']
    passed=bool(d['bearing'][0]>=.03 and d['bearing'][1]>0 and d['over6'][0]<=-.03 and d['over6'][2]<0 and
        all(d[k][0]>=0 for k in ('first','within1','valid','any3')) and max(d['p90'][0],d['median'][0])<=0)
    f={k:funnel(p[k],y) for k in ('base','tight','wide')}
    for key,a in allp.items():
        if key!='intact':f[key]=funnel(a['tight'],y)
    diffs={k:delta(f[k],f['base']) for k in ('tight','wide')}
    for key in allp:
        if key!='intact':diffs['tight-'+key]=delta(f['tight'],f[key])
    gain=diffs['tight']['hit']
    funnel_pass=bool(gain[0]>=.05 and gain[1]>0 and np.all(f['tight']['area']<=f['base']['area']+1e-6))
    accepted=p['accept']
    def subset(v,mask):
        if not mask.any():return {}
        return stats({k:a[mask] for k,a in v.items()})
    selective={k:subset(m[k],accepted) for k in ('T24','T25')}
    selective['rejected']=subset(m['T25'],~accepted)
    selective['fraction']=accepted.mean()
    # Expected mean rates from rejecting a uniformly random subset of equal size.
    selective['random_expected_rates']={k:v.mean() for k,v in m['T25'].items() if v.dtype==bool}
    selective['funnel']={k:subset(f[k],accepted) for k in ('tight','wide')}
    return dict(walks=len(y),changes=int((p['T24'][:,0]!=ids[:,0]).sum()),passed=passed,funnel_pass=funnel_pass,
                scores={k:stats(v) for k,v in m.items()},delta=df,selective=selective,
                funnels={k:stats(v) for k,v in f.items()},funnel_delta=diffs)

@torch.no_grad()
def lock():
    assert not (OUT/'lock.json').exists()
    rows=tf.load_split('val')
    blind={k:torch.cat([r['z']['moving_causal'][k] for r in rows]) for k in rows[0]['z']['moving_causal']}
    p=model(blind)
    x,ids,_,y,ok,_=dev('val')
    cfg=load_cfg()
    assert np.array_equal(p['T24'],ids.numpy())
    report=assess({'intact':p},y.numpy(),ok.numpy())
    for k in ('base','tight','wide'):
        assert np.isclose(report['funnels'][k]['hit'],cfg[k])
    assert np.isclose(report['selective']['fraction'],cfg['accepted'])
    save('val_report.json',report)
    save('lock.json',hashes())
    print('validation replay locked',report['scores']['T25'],flush=True)

@torch.no_grad()
def run(part):
    assert part in ('test','matched') and hashes()==t.w.read(OUT/'lock.json')
    assert not (OUT/(part+'_report.json')).exists()
    with patch.object(s,'OUT',OUT),patch.object(s,'BASE',BASE):
        data=s.data(part)
    z=s.blind(data)
    i=torch.arange(len(z['scan']))
    donor=i^1 if part=='matched' else (i//8)*8+(i+6)%8
    allp={}
    for condition in ('intact','swap','early_swap','final_only'):
        a=dict(z)
        for k in ('radio','feat'):
            v=z[k].clone()
            if condition=='swap':v=v[donor]
            if condition=='early_swap':v[:,:2]=v[donor,:2]
            if condition=='final_only':v[:,:2]=0
            a[k]=v
        allp[condition]=model(a)
        print(condition,'inference complete',flush=True)
    y=data['target'][:,-1].numpy()
    ok=data['ok'].numpy()
    report=assess(allp,y,ok)
    rows=t.w.read(OUT/(part+'.json'))
    sizes=np.repeat([r['size'] for r in rows],8)
    report['sizes']={}
    p=allp['intact']
    for size in np.unique(sizes):
        k=sizes==size
        report['sizes'][str(size)]={name:stats(metrics(p[name][k],y[k],ok[k])) for name in ('T24','T25')}
        report['sizes'][str(size)].update({name:stats(funnel(p[name][k],y[k])) for name in ('base','tight','wide')})
    np.savez_compressed(OUT/(part+'_predictions.npz'),target=y,ok=ok,size=sizes,donor=donor.numpy(),
                        **{c+'_'+k:a for c,row in allp.items() for k,a in row.items()})
    save(part+'_report.json',report)
    print(part,report['passed'],report['funnel_pass'],report['scores']['T25'])
if __name__=='__main__':
    torch.set_num_threads(3)
    if sys.argv[1]=='lock':lock()
    else:run(sys.argv[1])
