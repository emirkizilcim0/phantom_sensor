"""Paired by building, using the original left/right side standardization."""
from region_plan import NAMES, BASE
from transfer_score import read,weights,metrics,norm,OUT
import numpy as np
import json


def interval(values,groups,left):
    unique=np.unique(groups)
    by_group=np.array([[values[(groups==g)&(left==s)].sum(0) for s in (0,1)] for g in unique])
    n=np.array([[np.sum((groups==g)&(left==s)) for s in (0,1)] for g in unique])
    counts=np.random.default_rng(2919).multinomial(len(unique),np.ones(len(unique))/len(unique),4000)
    size=counts@n
    ok=(size>0).all(1)
    draws=(np.einsum('ij,jkl->ikl',counts[ok],by_group)/size[ok,:,None]).mean(1)
    return dict(valid=int(ok.sum()),limits=np.quantile(draws,[.025,.975],axis=0).T.tolist())


def evaluate():
    keys=['fusion_mean','context_mean','context','fusion','swap','off']
    with np.load(BASE/'outputs.npz') as data:
        d=dict(data)
    y=d['target']
    ri,q,donor,m=d['rows'][:,:4].astype(int).T
    registry=read('region/split.json')['rooms']
    assert np.all(norm(d['donor']-y)>=.99999)
    assert set(NAMES)==set(registry)
    for i,n in enumerate(NAMES):
        ix=ri==i
        assert set(q[ix])==set(donor[ix])==set(registry[n]['keep'])
        for pos in set(q[ix]):
            j=ix&(q==pos)
            assert np.array_equal(np.bincount(m[j]),[3,3,3])
            assert np.allclose(d['donor'][ix&(donor==pos)],y[j][0])
    for k in ('context','fusion'):
        assert np.allclose(d[k+'_heat'].sum(1),1,atol=1e-5)
        v=d[k+'_pred'].argmax(1)
        assert np.allclose(d[k],(np.stack([v%24,v//24],-1)-11.5)*.6,atol=1e-6)
    hit=lambda k: (norm(d[k]-y)<=2).astype(float)
    diff=np.stack([hit('fusion')-hit(k) for k in ('fusion_mean','context','swap','off')],1)
    result=dict(n=len(y),left=int(np.sum(y[:,1]>0)),scores={},raw={},rooms={},motions={},sides={})
    for key in keys:
        result['scores'][key]=metrics(y,d[key])
        result['raw'][key]=metrics(y,d[key],False)
    for i,name in enumerate(NAMES):
        t=ri==i
        result['rooms'][name]={k:metrics(y[t],d[k][t],False) for k in keys}
    for title,t in [('left',y[:,1]>0),('right',y[:,1]<=0)]:
        result['sides'][title]={k:metrics(y[t],d[k][t],False) for k in keys}
    for i,name in enumerate(['breathing','sway','shift']):
        t=m==i
        result['motions'][name]={k:metrics(y[t],d[k][t]) for k in keys}
    ci=interval(diff,ri,y[:,1]>0)
    result['valid_draws']=ci['valid']
    for i,key in enumerate(['readout','radio','swap','off']):
        result[key]=dict(gain=float(weights(y[:,1]>0)@diff[:,i]),ci=ci['limits'][i])
        print(key,result[key])
    for k,s in result['scores'].items():
        print(k,*(round(s[a],4) for a in ('median','p90','within1','within2','side')))
    (BASE/'scores.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    evaluate()
