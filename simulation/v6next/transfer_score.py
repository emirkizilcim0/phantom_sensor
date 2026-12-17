"""Paired evaluation at fixed side mass and with the observed side mix."""
import json
import numpy as np
from transfer_plan import OUT, PARTS

def read(p):
    return json.loads((OUT/p).read_text())

def norm(x):
    return np.linalg.norm(x,axis=-1)

def weights(side):
    m=side.mean()
    if m==1 or m==0:
        return np.full(len(side),1./len(side))
    return np.where(side,.5/m,.5/(1-m))/len(side)

def quant(x,w,p=.5):
    idx=x.argsort()
    return float(x[idx[np.searchsorted(w[idx].cumsum(),p-1e-10)]])

def metrics(y,xy,balanced=True):
    e=norm(xy-y)
    side=y[:,1]>0
    w=weights(side) if balanced else np.full(len(y),1/len(y))
    return dict(median=quant(e,w),p90=quant(e,w,.90),within1=float(w@(e<=1)),within2=float(w@(e<=2)),
                side=float(w@((xy[:,1]>0)==side)),x=quant(abs(y[:,0]-xy[:,0]),w),
                y=quant(abs(y[:,1]-xy[:,1]),w),mean=float(w@e))

def intervals(d,groups,f,b):
    y=d['target']
    _,index=np.unique(groups,return_inverse=True)
    rng=np.random.default_rng(2919)
    n=int(index.max()+1)
    counts=rng.multinomial(n,np.full(n,1/n),size=4000)
    side=y[:,1]>0
    err={k:norm(d[k]-y) for k in set([f,b,'context','map','geometry',f+'_swap',f+'_off'])}
    idx={k:v.argsort() for k,v in err.items()}
    donor=d['donor']
    toward=norm(d[f+'_swap']-donor)<norm(d[f]-donor)
    rows=[]
    for block in np.array_split(counts,40):
        w=block[:,index].astype(float)
        l=w[:,side].sum(1)
        r=w[:,~side].sum(1)
        ok=(l>0)&(r>0)
        w=w[ok]/(2*np.where(side[None],l[ok,None],r[ok,None]))
        def med(k):
            sel=(w[:,idx[k]].cumsum(1)>=.5-1e-10).argmax(1)
            return err[k][idx[k][sel]]
        a=med(f)
        rows.append(np.column_stack([med(b)-a,med('context')-a,
                      w@((err[f]<=1).astype(float)-(err[b]<=1)),med(f+'_swap')-a,
                      w@toward,med(f+'_off')-a,med('map')-a,med('geometry')-a]))
    z=np.concatenate(rows)
    names=['gain','vs_context','within1_gain','swap_penalty','toward','off_penalty','vs_map','vs_geometry']
    return dict(valid=len(z),**dict(zip(names,np.quantile(z,[.025,.975],axis=0).T.tolist())))

def score(part):
    choice=read('choice.json')
    manifest=read('split.json')
    f,b=choice['primary'],choice['baseline']
    with np.load(OUT/'predictions'/f'{part}.npz') as npz:
        d={k:npz[k] for k in npz.files if k not in ('heat','poses','maps')}
    y=d['target']
    ri,q,donor,m=d['rows'][:,:4].astype(int).T
    assert np.all(norm(d['donor']-y)>=.99999)
    names=PARTS[part]
    groups=np.array([manifest['rooms'][names[i]]['area'] for i in ri])
    for i,r in enumerate(names):
        ix=ri==i
        assert set(q[ix])==set(donor[ix])==set(manifest['rooms'][r]['keep'])
        for pos in np.unique(q[ix]):
            a=ix&(q==pos)
            z=ix&(donor==pos)
            assert np.array_equal(np.bincount(m[a]),[3,3,3]) and np.array_equal(np.bincount(m[z]),[3,3,3])
            assert np.allclose(d['donor'][z],y[a][0])
    d['centre']=np.zeros_like(y)
    d['mean']=np.broadcast_to(choice['trainmean'],y.shape)
    keys=list(choice['val'])+[f+'_swap',f+'_off','only_swap','only_off','centre','mean']
    def section(take,balance=True):
        w=weights(y[take,1]>0) if balance else np.full(sum(take),1/sum(take))
        table={k:metrics(y[take],d[k][take],balance) for k in keys}
        diff=norm(d[f]-d['donor'])-norm(d[f+'_swap']-d['donor'])
        return dict(n=int(take.sum()),left=int(sum(y[take,1]>0)),scores=table,
                    gain=table[b]['median']-table[f]['median'],toward=float(w@(diff[take]>0)),
                    swap_shift=quant(norm(d[f]-d[f+'_swap'])[take],w),
                    ties=float(w@(diff[take]==0)))
    all_rows=ri>=0
    report=section(all_rows)
    report['raw']=section(all_rows,False)
    report['motions']={k:section(m==i) for i,k in enumerate(['breathing','sway','shift'])}
    report['sides']={k:section(t,False) for k,t in [('left',y[:,1]>0),('right',y[:,1]<=0)]}
    report['rooms']={r:section(ri==i,False) for i,r in enumerate(names)}
    report['seeds']={k:[metrics(y,v) for v in d[k+'_seeds']] for k in choice['val']}
    report['ci']=intervals(d,groups,f,b)
    report['checks']=dict(gain=report['gain']>=.30,positive=report['ci']['gain'][0]>0,
                       swaps=report['toward']>=.6,body=report['scores'][f]['median']<report['scores'][f+'_off']['median'])
    report['pass']=all(report['checks'].values())
    print(part,'primary',f,'baseline',b,'gain',report['gain'],'toward',report['toward'],'CI',report['ci'],'pass',report['pass'])
    for k,s in report['scores'].items():
        print(k,*[round(s[h],3) for h in ('median','within1','within2','p90','side')])
    return report


if __name__=='__main__':
    result={p:score(p) for p in ['fresh','repeat']}
    (OUT/'scores.json').write_text(json.dumps(result,indent=2))
