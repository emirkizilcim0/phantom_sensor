"""One locked evaluation. Resample buildings and retain all eight walks together."""
import json
import numpy as np
import torch
import t14_fit as t
from t14_fit import OUT,w,N,XY
from models import walk_sensing as ws
from models.funnel import contains

def sectors(p,idx,y,narrow=False):
    sectors=[ws.sector(h,XY[i]) for h,i in zip(p.numpy(),idx[:,0].numpy())]
    if narrow:
        for f in sectors:f['width_deg']*=.7
    area=np.array([np.deg2rad(f['width_deg'])*(f['far']**2-f['near']**2)/2 for f in sectors])
    hit=np.array([contains(f,np.zeros(2),pt) for f,pt in zip(sectors,y)])
    return area,hit

def auc(score,truth):
    diff=score[truth,None]-score[~truth]
    return float(((diff>0)+.5*(diff==0)).mean()) if diff.size else None

@torch.no_grad()
def run(part):
    assert w.read(OUT/'lock.json')==t.hashes()
    assert not (OUT/(part+'_report.json')).exists()
    cfg=w.read(OUT/'choice.json')
    states=torch.load(OUT/'focus.pt',weights_only=True,map_location='cpu')
    z=t.extract(part)
    y=z['target'][:,-1].numpy()
    cells=np.floor(y/.6+12).astype(int)
    assert ((cells>=0)&(cells<24)).all()
    flat=cells[:,1]*24+cells[:,0]
    base=t.baseline(z)
    area,sector=sectors(base[1],base[0],y)
    budget=np.floor(area*.7/.36)
    nb=len(y)//N
    ix=(np.random.default_rng(1414).integers(nb,size=(5000,nb,1))*N+np.arange(N)).reshape(5000,-1)
    def paired(a,b,p90=False):
        def statistic(x,axis):return np.percentile(x,90,axis=axis) if p90 else x.mean(axis)
        delta=statistic(a[ix],1)-statistic(b[ix],1)
        return [float(statistic(a,0)-statistic(b,0)),*np.percentile(delta,[2.5,97.5]).tolist()]
    results={}
    arrays=dict(y=y,area=area,sector=sector)
    distances={}
    for kind in ('T12','full','map','shuffle'):
        if kind=='T12':
            idx,p=base
        else:
            name='full' if kind=='shuffle' else kind
            inputs=dict(z)
            if kind=='shuffle':
                for k in ('radio','feat'):
                    inputs[k]=z[k].reshape(nb,N,3,-1).roll(1,1).reshape_as(z[k])
            pred=t.forward(t.load(states[name],name=='full'),inputs)
            idx,p=t.decode(pred,inputs,cfg[name])
        metrics,d=t.measure(idx,z)
        distances[kind]=d
        if kind!='T12':
            risk=pred[3].sigmoid().gather(1,idx[:,:1]).flatten().numpy()
            true=d[:,0]>6
            metrics.update(auc=auc(risk,true),brier=np.mean((risk-true)**2),
                           constant_brier=true.mean()*(1-true.mean()),
                           low_half_over6=true[risk.argsort()[:len(y)//2]].mean(),
                           high_half_over6=true[risk.argsort()[len(y)//2:]].mean())
            arrays[kind+'_risk']=risk
        ranks=p.argsort(descending=True).argsort().numpy()
        hit=ranks[np.arange(len(y)),flat]<budget
        a,h=sectors(p,idx,y,True)
        metrics.update(priority=hit.mean(),narrow_area=a.mean(),narrow_coverage=h.mean())
        results[kind]=metrics
        arrays[kind+'_priority']=hit
        arrays[kind+'_narrow']=h
        arrays[kind+'_idx']=idx.numpy()
        arrays[kind+'_dist']=d
        arrays[kind+'_heat']=p.numpy()
    main=distances['full']
    contrasts={}
    for kind,d in distances.items():
        if kind=='full':continue
        contrasts[kind]=dict(p90=paired(main[:,0],d[:,0],True),
            first=paired(main[:,0]<2,d[:,0]<2),any3=paired(main.min(1)<2,d.min(1)<2),
            over6=paired(main[:,0]>6,d[:,0]>6),
            priority=paired(arrays['full_priority'],arrays[kind+'_priority']))
    ref=contrasts['T12']
    vs=paired(arrays['full_priority'],sector)
    report=dict(buildings=nb,walks=len(y),sector_area=area.mean(),sector_hit=sector.mean(),
      priority_area=(budget*.36).mean(),results=results,delta=contrasts,priority_vs_sector=vs,
      narrow_vs_sector=paired(arrays['full_narrow'],sector),
      localization_pass=ref['p90'][0]<=-.30 and ref['p90'][2]<0 and min(ref['first'][0],ref['any3'][0])>=-.02,
      priority_pass=vs[1]>-.03 and ref['priority'][1]>0)
    np.savez_compressed(OUT/(part+'_predictions.npz'),**arrays)
    t.save(part+'_report.json',report)
    print(json.dumps(report,default=float,indent=2))
if __name__=='__main__':
    torch.set_num_threads(3)
    run('test')
