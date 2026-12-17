"""Paired building bootstrap. Keep first-guess performance separate from candidate coverage."""
import numpy as np
from t3_audit import OUT,read,save,stats,sidew

KEYS=['old_csi','old_nocsi','map','x','shuffled','swap','off','b3']

def run():
    with np.load(OUT/'predictions.npz') as z:
        v={k:z[k] for k in KEYS+['target','rows','names','donor']}
    y=v['target']
    r=v['rows']
    room=r[:,0].astype(int)
    names=list(v['names'])
    n=len(names)
    assert n==14 and len(set(names))==n
    assert len(set(zip(room,r[:,1])))==len(y)//8
    for i in range(n):
        assert np.unique(r[room==i,1:2],return_counts=True)[1].min()==8
    out={}
    def summary(k,i):
        t=y[i]
        w=sidew(t)
        p=v[k][i]
        e=np.linalg.norm(p-t[:,None],axis=2)
        m=stats(p[:,0],t,w)
        m.update(top3=float(np.average(e.min(1)<2,weights=w)),raw3=float((e.min(1)<2).mean()),
                 raw1=float((e[:,0]<2).mean()),top3_median=float(np.median(e.min(1))))
        return m
    out['overall']={k:summary(k,slice(None)) for k in KEYS}
    out['motion']={mode:{k:summary(k,r[:,3]==j) for k in KEYS} for j,mode in enumerate(['B','BS','L','S'])}
    out['by_building']={name:{k:summary(k,room==j) for k in KEYS} for j,name in enumerate(names)}
    # Resample paired buildings. Recompute weights by true side inside every resample.
    rng=np.random.default_rng(23890)
    freq=rng.multinomial(n,[1/n]*n,4000)
    # Proposals and targets in each motion are paired over all models.
    def boot(sub):
        j=room[sub];target=y[sub];s=target[:,1]>0
        counts=freq[:,j].astype(np.float32)
        den1=counts[:,s].sum(1);den2=counts[:,~s].sum(1)
        good=(den1*den2)>0
        weights=counts[good]/(np.where(s[None],den1[good,None],den2[good,None])*2)
        def compute(k):
            p=v[k][sub]
            e=np.linalg.norm(p-target[:,None],axis=2)
            a=e[:,0].argsort()
            med=e[a,0][(weights[:,a].cumsum(1)>=.5).argmax(1)]
            return np.stack([weights@(e.min(1)<2),weights@(e[:,0]<2),med,weights@(e[:,0]<1)],1)
        vals={k:compute(k) for k in KEYS}
        def diff(k,l):
            z=vals[k]-vals[l]
            z[:,2]*=-1
            return dict(zip(['top3','within_2','median_gain','within_1'],np.percentile(z,[2.5,97.5],axis=0).T.tolist()))
        return {k+'-'+l:diff(k,l) for k,l in [('x','old_csi'),('x','old_nocsi'),('map','old_csi'),
            ('map','old_nocsi'),('x','map'),('x','shuffled'),('x','off'),('b3','x'),('b3','map')]}
    out['ci']=boot(slice(None))
    out['active_ci']=boot(r[:,3]!=3)
    out['active']={k:summary(k,r[:,3]!=3) for k in KEYS}
    out['sites']=len(y)//8
    out['left_fraction']=float((y[:,1]>0).mean())
    out['n_trials']=len(y)
    d=v['donor']
    a=v['x'][:,0];b=v['swap'][:,0]
    toward=np.linalg.norm(b-d,axis=-1)<np.linalg.norm(a-d,axis=-1)
    out['swap']=dict(toward=float(toward.mean()),change=float((a!=b).any(1).mean()),
                     median_move=float(np.median(np.linalg.norm(a-b,axis=1))))
    out['distinct']={k:float((np.linalg.norm(v[k][:,[0,0,1]]-v[k][:,[1,2,2]],axis=2).min(1)>1.e-4).mean()) for k in KEYS}
    for k,m in out['overall'].items():
        print(k,*[round(m[j],4) for j in ['median','p90','within_1','within_2','top3','correct_side','over_5','raw3']])
    for k,m in out['ci'].items():print(k,np.round(list(m.values()),3).flatten())
    print(out['left_fraction'],out['swap'])
    save(OUT/'scores.json',out)

if __name__=='__main__':run()
