"""Offline, exploratory T23 review using saved predictions only. No fitting."""
from pathlib import Path
import numpy as np
from scipy.ndimage import label
import json,hashlib

root=Path(__file__).resolve().parents[2]
out=root/'slam_out/v6_next/transfer_23'
cache=Path('D:/kiroshi_cache/v6_next/transfer_23')
grid=np.stack(np.meshgrid(*[(np.arange(24,dtype=np.float32)-11.5)*.60]*2),-1).reshape(-1,2)
def assess(split):
    rows=json.loads((out/f'{split}.json').read_text())
    a=np.load(out/f'{split}_predictions.npz')
    key='moving_causal_intact_'
    y=a[key+'y']
    ids=a[key+'T19_ids']
    assert np.array_equal(np.sort(ids,1),np.sort(a[key+'T23_ids'],1))
    status=[]
    for i,r in enumerate(rows):
        s=slice(i*8,i*8+8)
        with np.load(cache/(r['name']+'.npz')) as z,np.load(cache/(r['name']+'_trip.npz')) as trip:
            bot=z['s']
            target=trip['paths'][:,-1]
            assert np.allclose(target-bot,y[s])
            clear=z['clear']
            comp,_=label(clear>.30)
            def cells(p):return np.floor((p-z['origin'])/z['res']).astype(int)
            rb=comp[tuple(cells(bot)[::-1])]
            assert rb>0
            xy=np.concatenate([grid[ids[s]]+bot,target[:,None]],axis=1)
            x,j=cells(xy).transpose(2,0,1)
            inside=(x>=0)&(j>=0)&(x<clear.shape[1])&(j<clear.shape[0])
            xx=x.clip(0,clear.shape[1]-1);jj=j.clip(0,clear.shape[0]-1)
            status.extend(np.select([~inside,clear[jj,xx]<=.30,comp[jj,xx]!=rb],[0,1,2],default=3))
    flags=np.asarray(status)
    dist=np.linalg.norm(grid[ids]-y[:,None],axis=-1)
    d=dist[:,0]
    assert np.allclose(d,a[key+'_T19__median'])
    n=len(rows)
    draws=(np.random.default_rng(2309).integers(n,size=(5000,n,1))*8+np.arange(8)).reshape(5000,-1)
    def stat(v):
        return np.stack([np.median(v,axis=-1),np.percentile(v,90,axis=-1),(v>6).mean(-1),(v<2).mean(-1),(v<1).mean(-1)],-1)
    baseline=stat(d[draws])
    def score(x):
        v=stat(x)
        delta=stat(x[draws])-baseline
        return dict(zip(['median','p90','over6','within2','within1'],np.stack([v,v-stat(d),*np.percentile(delta,[2.5,97.5],axis=0)],1).round(5).tolist()))
    result=dict(first=np.bincount(flags[:,0],minlength=4).tolist(),truth=np.bincount(flags[:,3],minlength=4).tolist(),
                big=np.bincount(flags[d>6,0],minlength=4).tolist(),any3=float((dist.min(1)<2).mean()),all_over6=int((dist.min(1)>6).sum()),
                alternate_hit=int(((dist.min(1)<2)&(d>6)).sum()))
    for k in ('T19','T23','map_twin'):
        result[k]=score(np.linalg.norm(grid[a[key+k+'_ids'][:,0]]-y,axis=-1))
    for k in ('T19','T23'):
        result[k+'_swapped']=score(np.linalg.norm(grid[a['moving_causal_all_swap_'+k+'_ids'][:,0]]-y,axis=-1))
    for threshold,k in enumerate(('inside','clear','connected'),1):
        idx=(flags[:,:3]>=threshold).argmax(1)
        result[k]=score(dist[np.arange(len(d)),idx])
    return result

if __name__=='__main__':
    locks=json.loads((out/'lock.json').read_text())
    assert all(hashlib.sha256((root/k).read_bytes()).hexdigest()==v for k,v in locks.items())
    result={k:assess(k) for k in ('test','matched')}
    path=root/'docs/reports/transfer_23_2026-12-19/independent_review.json'
    path.write_text(json.dumps(result,indent=2))
    for split,r in result.items():
        print(split)
        for k,v in r.items():print(k,v if not isinstance(v,dict) else [q[0] for q in v.values()])
