"""Frozen first-listen and full-trip decisions. Score paired walks by whole building."""
from common import *
from train import predict
import torch
from scipy.stats import rankdata
from models.mobile_locator import MobileLocator
from t9_search import scan

def orbit(raw,rows):
    loc=None
    errors=[]
    for i,r in enumerate(rows):
        a=np.load(OUT/'data'/(r['name']+'_trip.npz'))
        if loc is None:loc=MobileLocator(a['tx'])
        else:loc.tx=a['tx'].copy()
        scans=[scan(v,r['name']+str(j)) for j,v in enumerate(a['ranges'])]
        for w in range(8):
            loc.reset()
            steps=[]
            for j,t in enumerate([399,1099,2024]):
                q=loc.listen(t/100.,a['poses'][j],scans[j],raw[i*8+w,j])
                assert q['listens']==j+1
                steps.append(np.linalg.norm(a['paths'][w,t]-q['regions'],axis=1))
            errors.append(steps)
    return np.asarray(errors)

def boot(z):
    means=z.reshape(24,8).mean(1)
    draws=means[indices].mean(1)
    return [float(x) for x in [z.mean(),*np.quantile(draws,[.025,.975])]]

def row(s,th,dist):
    p,n=s.astype(float)>=th
    rank=rankdata(s.flatten())[:len(p)].sum()
    auc=(rank-len(p)*(len(p)+1)/2)/(len(p)**2)
    return dict(threshold=th,positive=int(p.sum()),false=int(n.sum()),recall=boot(p),fpr=boot(n),
                first2=boot(p & (dist[:,0]<2)),any2=boot(p & (dist.min(1)<2)),auc=float(auc))

def score(scores,lock,dist):
    groups={'A':{},'C':{},'Trip':{}}
    gains={}
    alerts={k:{} for k in groups}
    for mode,name,s in modes(scores):
        th=lock['thresholds'][mode+'_'+name]
        for endpoint,k in ([('A',0),('C',2)] if mode=='Stop' else [('Trip',2)]):
            z=s[:,:,k] if mode=='Stop' else s
            groups[endpoint][name]=row(z,th,dist[:,k])
            alerts[endpoint][name]=(z[0].astype(float)>=th).astype(float)
            if name in lock['native']:
                groups[endpoint][name+'_native']=row(z,lock['native'][name],dist[:,k])
    for key,candidate in [('A','B3c-4'),('C','B3c-4'),('Trip','B3c-12')]:
        comps=['Orbit','v4']+(['B3c-4'] if key=='Trip' else [])
        gains[key]={b:boot(alerts[key][candidate]-alerts[key][b]) for b in comps}
    return dict(groups=groups,paired=gains)

indices=np.random.default_rng(203198).integers(24,size=(10000,24))
if __name__=='__main__':
    torch.set_num_threads(3)
    lock=read(OUT/'lock.json')
    assert hashes()==lock['inputs']
    assert sha(OUT/'test.json')==read(OUT/'test_lock.json')['manifest']
    for filename,digest in lock['weights'].items():assert sha(OUT/filename)==digest
    rows=read(OUT/'test.json')
    assert len(rows)==24 and read(OUT/'audit_test.json')['visible']==0
    data=get('test')
    out={}
    for label,level in [('primary',.02),('noise_x1.5',.03)]:
        raw=draw(data,788511,level)
        scores,native=baselines(raw)
        assert native==lock['native']
        for k in [1,3]:scores['B3c-'+str(k*4)]=predict(raw,k,'cuda')
        assert all(np.isfinite(s).all() for s in scores.values())
        dist=orbit(raw[0],rows)
        assert dist.shape==(192,3,3) and np.isfinite(dist).all()
        np.savez(OUT/(label+'_results.npz'),errors=dist,**scores)
        out[label]=score(scores,lock,dist)
        out[label]['orbit_ungated']={'first2':boot(dist[:,-1,0]<2),'any2':boot(dist[:,-1].min(1)<2)}
        for key,group in out[label]['groups'].items():
            for name,r in group.items():
                print(label,key,name,r['positive'],r['false'],*[round(r[t][0]*100,1) for t in ['first2','any2']],round(r['auc'],3),flush=True)
        print(out[label]['paired'],flush=True)
    assert hashes()==lock['inputs']
    save(OUT/'scores.json',out)
