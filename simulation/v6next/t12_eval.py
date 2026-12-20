"""Validation and one independent assessment with paired building bootstrap."""
import sys,json
import numpy as np
import torch
import t12_train as t
from t12_train import N,OUT,w,ts,XY

def load():
    nets=[]
    for state in torch.load(OUT/'models.pt',map_location='cpu',weights_only=True)['models']:
        net=t.MobileSearch()
        net.load_state_dict(state);nets.append(net.eval())
    return nets

def split(data,mobile):
    return {k:v.reshape(-1,2,N,*v.shape[1:])[:,0 if mobile else 1].flatten(0,1) for k,v in data.items()}

def stats(distance,clearance,side):
    def balanced(v):
        return .5*(v[...,side].mean(-1)+v[...,~side].mean(-1))
    return dict(first=balanced(distance[...,0]<2),within1=balanced(distance[...,0]<1),
                coverage=balanced(distance.min(-1)<2),valid=clearance.mean((-1,-2)),
                clear_hit=balanced(((distance<2)&clearance).any(-1)),
                median=np.median(distance[...,0],axis=-1),p90=np.percentile(distance[...,0],90,axis=-1),
                over6=(distance[...,0]>6).mean(-1))

def bootstrap(distances,side):
    rng=np.random.default_rng(1313)
    n=len(side)//N
    ix=(rng.integers(0,n,size=(10000,n,1))*N+np.arange(N)).reshape(10000,-1)
    left=side[ix]
    assert min(left.sum(1)) and min((~left).sum(1))
    def calc(d):
        a=d[ix]
        def balanced(v):
            return .5*((v*left).sum(1)/left.sum(1)+(v*~left).sum(1)/(~left).sum(1))
        ans=dict(first=balanced(a[:,:,0]<2),coverage=balanced(a.min(2)<2),median=np.median(a[:,:,0],axis=1),
                 p90=np.percentile(a[:,:,0],90,axis=1))
        return ans
    b=calc(distances['mobile'])
    others={k:calc(v) for k,v in distances.items() if k!='mobile'}
    others['shuffle_history']={k:np.mean([others['shuffle'+str(i)][k] for i in range(1,N)],0) for k in b}
    return {m:{k:np.percentile(b[k]-a[k],[2.5,97.5]).tolist() for k in b} for m,a in others.items()
            if not m.startswith('shuffle') or m=='shuffle_history'}

@torch.inference_mode()
def run(part):
    test=part=='test'
    assert (OUT/f'audit_{part}.json').exists()
    if test:
        assert t.hashes()==w.read(OUT/'lock.json')
        assert not (OUT/'test_results.json').exists()
    else:assert not (OUT/'test.json').exists()
    raw=t.features(part)
    nets=load()
    decode=ts.load_decoder()
    d=split(raw,True)
    fixed=split(raw,False)
    y=d['target'][:,-1].numpy();side=y[:,1]>0
    ok=d['ok'].numpy()
    shift=(d['target']-d['tx']).numpy()
    displacement=np.linalg.norm(shift[:,-1]-shift[:,0],axis=-1)
    predictions={};distances={};results={}
    def score(method,z,logits):
        picks,heat=decode(logits,z['valid'][:,-1])
        idx=picks.numpy()
        assert (np.diff(np.sort(idx,axis=1),axis=1)>0).all()
        predictions[method]=idx
        distances[method]=np.linalg.norm(XY[idx]-y[:,None],axis=2)
        valid=np.take_along_axis(ok,idx,axis=1)
        results[method]=stats(distances[method],valid,side)
        if method=='mobile':predictions['heat']=heat.numpy()
    def network(z,history=3):
        return torch.stack([m(*(z[k][:,-history:] for k in t.KEYS))[0][:,-1] for m in nets]).mean(0)
    score('mobile',d,network(d))
    score('stationary',fixed,network(fixed))
    score('last',d,network(d,1))
    score('last_t10',d,(d['base']+d['radio'])[:,-1])
    score('scan',d,d['base'][:,-1])
    score('two',d,network(d,2))
    assert torch.equal(network(d,1),network(fixed,1))
    # Remove the entire earlier radio history without moving the map, time or current evidence.
    for i in range(1,N):
        z=dict(d)
        for k in ('radio','feat'):
            z[k]=d[k].clone()
            v=z[k][:,:2]
            z[k][:,:2]=v.reshape(-1,N,*v.shape[1:]).roll(i,1).reshape_as(v)
            assert torch.equal(z[k][:,-1],d[k][:,-1])
        score('shuffle'+str(i),z,network(z))
    ci=bootstrap(distances,side)
    sh=[results.pop('shuffle'+str(i)) for i in range(1,N)]
    results['shuffle_history']={k:np.mean([r[k] for r in sh]) for k in sh[0]}
    paired={m:{k:[results['mobile'][k]-results[m][k],*lim] for k,lim in row.items()} for m,row in ci.items()}
    breakdown={}
    for key,sel in [('under_2m',displacement<2),('at_least_2m',displacement>=2)]:
        breakdown[key]=dict(n=int(sel.sum()),first={k:float((distances[k][sel,0]<2).mean()) for k in
                  ('mobile','stationary','last','last_t10')} if sel.any() else {})
    passed=all(paired[k]['first'][0]>=.05 and paired[k]['first'][1]>0 for k in ('last','last_t10'))
    report=dict(rooms=len(y)//N,walks=len(y),results=results,paired=paired,displacement=breakdown,
                history_pass=passed,mobility_pass=bool(paired['stationary']['first'][1]>0))
    np.savez_compressed(OUT/f'{part}_predictions.npz',**predictions,y=y,ok=ok,displacement=displacement)
    w.save(OUT/f'{part}_results.json',json.loads(json.dumps(report,default=float,allow_nan=False)))
    print(part,'history pass',passed,'mobility pass',report['mobility_pass'])
    for k,r in results.items():print(k,*[round(float(r[m]),4) for m in ('first','coverage','median','p90')])
    if not test:w.save(OUT/'lock.json',t.hashes())

if __name__=='__main__':
    torch.set_num_threads(3)
    run(sys.argv[1])
