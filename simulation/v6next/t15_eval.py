"""Paired test of T15 against frozen experts. No tuning and no excluded walks."""
import numpy as np
import torch
import t15_fit as f
from t15_fit import t,OUT,N
from t14_eval import sectors,auc
from models.risk_fusion import decide

def evaluate(z,states,config):
    x,a,b=f.features(z)
    def fuse(x):
        out=f.ensemble(states,x)
        return decide(out,t.ts.load_decoder(),config['params'])
    idx,p,risk=fuse(x)
    shuffled=dict(z)
    for k in ('radio','feat'):
        shuffled[k]=z[k].reshape(-1,N,3,z[k].size(-1)).roll(1,1).reshape_as(z[k])
    shift=fuse(f.features(shuffled)[0])
    models=dict(T12=a,T14=b,T15=(idx,p),map=f.expert(z,'map')[0],shuffle=shift[:2])
    y=z['target'][:,-1].numpy()
    cells=np.floor(y/.6+12).astype(int)
    assert ((cells>=0)&(cells<24)).all()
    flat=cells[:,1]*24+cells[:,0]
    area,basehit=sectors(a[1],a[0],y)
    risk=risk.numpy()
    # Allocate more cells when predicted risk is high. Same case-wise allowance for every model.
    group=np.searchsorted(config['risk_quartiles'],risk,side='right')
    fraction=np.array([.48,.60,.72,.90])[group]
    budget=np.floor(area*fraction/.36)
    warn=group==3
    n=len(y)//N
    rng=np.random.default_rng(1515)
    boot=(rng.integers(n,size=(5000,n,1))*N+np.arange(N)).reshape(5000,-1)
    def compare(v,b,quantile=False):
        def stat(q,axis):return np.percentile(q,90,axis=axis) if quantile else q.mean(axis)
        delta=stat(v[boot],1)-stat(b[boot],1)
        return [float(stat(v,0)-stat(b,0)),*np.percentile(delta,[2.5,97.5]).tolist()]
    stats={}
    scores={}
    arrays=dict(target=y,sector_area=area,sector=basehit,risk=risk,warn=warn,budget=budget)
    for name,(picks,heat) in models.items():
        assert torch.all(picks.sort(1).values.diff(dim=1)>0)
        m,d=t.measure(picks,z)
        valid=z['ok'].gather(1,picks).numpy()
        conn=z['connected'].gather(1,picks).numpy()
        ranks=heat.argsort(descending=True).argsort().numpy()
        priority=ranks[np.arange(len(y)),flat]<budget
        narrow_area,narrow=sectors(heat,picks,y,True)
        m.update(priority=priority.mean(),narrow=narrow.mean(),narrow_area=narrow_area.mean(),
                 connected=conn.mean(),connected_hit=((d<2)&conn).any(1).mean())
        stats[name]=m
        scores[name]=dict(first=d[:,0]<2,any3=d.min(1)<2,p90=d[:,0],over6=d[:,0]>6,
                          valid=valid.mean(1),connected=conn.mean(1),clear_hit=((d<2)&valid).any(1),priority=priority)
        for key,q in dict(dist=d,idx=picks.numpy(),heat=heat.numpy(),priority=priority,valid=valid,
                          connected=conn,narrow=narrow).items():arrays[name+'_'+key]=q
    main=scores['T15']
    ci={name:{k:compare(main[k],row[k],k=='p90') for k in main}
        for name,row in scores.items() if name!='T15'}
    by_risk={}
    for key,mask in [('warn',warn),('recommend',~warn)]:
        by_risk[key]=dict(count=int(mask.sum()))
        if mask.any():
            for name in ('T12','T14','T15'):
                d=arrays[name+'_dist'][mask]
                by_risk[key][name]=dict(median=np.median(d[:,0]),p90=np.percentile(d[:,0],90),
                  first=(d[:,0]<2).mean(),any3=(d.min(1)<2).mean(),misses=int((d[:,0]>6).sum()))
    experts=[ci['T12'],ci['T14']]
    vs=compare(main['priority'],basehit)
    fraction_used=(budget*.36).mean()/area.mean()
    report=dict(buildings=n,walks=len(y),scores=stats,delta=ci,sector_area=area.mean(),sector_hit=basehit.mean(),
        adaptive_area=(budget*.36).mean(),fraction_used=fraction_used,priority_vs_sector=vs,
        narrow_vs_sector=compare(arrays['T15_narrow'],basehit),
        warning_auc=auc(risk,main['over6']),risk_groups=by_risk,
        localization_pass=bool(all(r['p90'][0]<=-.30 and r['p90'][2]<0 and min(r['first'][0],r['any3'][0])>=-.02 for r in experts)),
        physical_pass=bool(all(r['valid'][1]>0 and r['clear_hit'][0]>=-.02 for r in experts)),
        adaptive_pass=bool(fraction_used<=.75 and vs[1]>-.03 and all(r['priority'][1]>0 for r in experts)))
    return report,arrays

@torch.no_grad()
def run():
    assert t.hashes()==t.w.read(t.OUT/'lock.json')
    assert f.hashes()==t.w.read(OUT/'lock.json')
    assert not (OUT/'test_report.json').exists()
    states=torch.load(OUT/'risk.pt',map_location='cpu',weights_only=True)
    report,arrays=evaluate(f.data('test'),states,t.w.read(OUT/'settings.json'))
    np.savez_compressed(OUT/'test_predictions.npz',**arrays)
    f.save('test_report.json',report)
    print(report['scores']['T15'],report['localization_pass'],report['physical_pass'],report['adaptive_pass'])

if __name__=='__main__':
    torch.set_num_threads(3)
    run()
