"""Paired tests of physical feasibility and within-room ranking, on frozen unseen rooms."""
import numpy as np
import torch
from t3_audit import gp,sidew,stats
from t4_floor import truth
from t4_rank import OUT,save,read,paired_indices,differences,score,groups
from t4_rooms import AREAS

def ci(values):
    return np.percentile(values,[2.5,97.5],axis=0).tolist()

def bootstrap(n):
    return np.random.default_rng(108117).multinomial(n,np.ones(n)/n,size=4000)

def geometry(d):
    gp.sim.AREA_DIR=AREAS
    meta=read(OUT/'rooms.json')
    result=[]
    for i,name in enumerate(d['names']):
        r=meta[name]
        p=np.vstack([d['old'][i],d['proposals'][i]])+[2,0]
        f=r['frame']
        world=p@np.stack([f['u'],f['v']])+np.array(f['origin'])
        w=gp.sim.load_window(r['area'],r['plan']['window'])
        floor,clear=truth(w,f,p)
        path,wins=gp.timeline([np.asarray(r['stops_world'][k]) for k in r['routes']['DIV5']['stops']],10.,np.asarray(f['u']),w,gp.free_grid(w))
        scans=path[np.arange(0,len(path),100/5.5).astype(int)]
        assert len(scans)==r['scans']
        allp=np.vstack([world,r['positions_world']])
        seen=gp.visible(w,np.unique(scans,axis=0),allp,.32)
        assert not seen[6:].any()
        result.append(np.stack([floor,clear,clear&~seen[:6]],1).reshape(2,3,3))
    result=np.stack(result)
    n=len(result)
    dist=bootstrap(n)/n
    metrics={}
    for j,key in enumerate(('floor','clear','clear_hidden')):
        a=result[:,:,:,j].mean(-1)
        delta=a[:,1]-a[:,0]
        metrics[key]=dict(old=float(a[:,0].mean()),new=float(a[:,1].mean()),gain=float(delta.mean()),
                          ci=ci(dist@delta),by_rank=result[:,:,:,j].mean(0).tolist())
    return metrics,result

def inference(d,dev='cpu'):
    conf=read(OUT/'rank_selection.json')
    idx=d['rows'][:,0].astype(int)
    prior=d['prior'][idx]
    s={}
    pick={'map':np.zeros(len(idx),int)}
    assert np.all(prior[:,0]>=prior.max(1)-1e-5)
    for k in ['natural','plant','off','hi','b3','swap']:
        s[k]=score(d,k,dev)
        weight=conf['plant' if k=='plant' else 'natural']['experimental']
        pick[k]=(prior+weight*s[k]).argmax(1)
    pick['pure']=s['natural'].argmax(1)
    perm=np.empty(len(idx),int)
    rng=np.random.default_rng(92587)
    for g in groups(d['rows']):perm[g]=rng.permutation(g)
    pick['example_shuffle']=pick['natural'][perm]
    return s,pick

def ranking(d,s,pick):
    y,rows=d['y'],d['rows']
    rid=rows[:,0].astype(int)
    n=len(d['names'])
    pp=d['proposals'][rid]
    dist=np.linalg.norm(pp-y[:,None],axis=-1)
    hits=dist<2.
    covered=hits.any(1)
    a=np.arange(len(y))
    w=sidew(y)
    old=d['old'][rid]
    previous=np.linalg.norm(old-y[:,None],axis=-1)
    outcomes={'old':(previous[:,0]<2).astype(float),'old_top3':(previous.min(1)<2).astype(float),'top3':covered.astype(float)}
    outcomes.update({k:hits[a,t].astype(float) for k,t in pick.items()})
    outcomes['shuffled']=np.empty(len(a))
    for g in groups(rows):
        p=np.bincount(pick['natural'][g],minlength=3)/len(g)
        outcomes['shuffled'][g]=hits[g]@p
    out={}
    for k,t in pick.items():
        est=pp[a,t]
        out[k]=stats(est,y,w)
        out[k]['changed']=float(np.mean(t!=0))
    out['old']=stats(old[:,0],y,w)
    out['old']['top3']=float(np.average(previous.min(1)<2,weights=w))
    def metrics(mask):
        weights=sidew(y[mask])
        return {k:float(np.average(u[mask],weights=weights)) for k,u in outcomes.items()}
    overall=metrics(np.ones(len(y),bool))
    m={name:metrics(rows[:,3]==j) for j,name in enumerate(['breathing','sway','lean','still'])}
    m['nonstatic']=metrics(rows[:,3]!=3)
    c=bootstrap(n)
    def resample(mask):
        result={k:np.zeros(len(c)) for k in outcomes}
        for left in (True,False):
            ix=mask&((y[:,1]>0)==left)
            freq=c@np.bincount(rid[ix],minlength=n).astype(float)
            assert np.min(freq)>0
            for k,u in outcomes.items():
                result[k]+=.5*(c@np.bincount(rid[ix],weights=u[ix],minlength=n))/freq
        return result
    boot=resample(np.ones(len(y),bool))
    tests={}
    for k,j in [('natural','map'),('natural','shuffled'),('natural','off'),('pure','shuffled'),('hi','map'),
                ('b3','map'),('map','old'),('natural','old'),('top3','old_top3'),('plant','map')]:
        tests[k+'-'+j]=dict(delta=overall[k]-overall[j],interval=ci(boot[k]-boot[j]))
    # Secondary control compares choices only when the radio changes the map's first choice.
    def swap():
        p=pp[a,pick['natural']]
        z=pp[a,pick['swap']]
        donor=d['donor']
        return dict(changed=float((pick['natural']!=pick['swap']).mean()),
                    toward=float((np.linalg.norm(z-donor,axis=1)<np.linalg.norm(p-donor,axis=1)).mean()))
    pair=paired_indices(d)
    ix=rid[pair[0]]
    assignment={}
    for k,z in s.items():
        logits=differences(z,pair)
        correct=(logits>0)+.5*(logits==0)
        def acc(j):
            mask=np.ones(len(ix),bool) if j is None else rows[pair[0],3]==j
            rr=np.unique(ix[mask])
            vals=np.array([correct[mask&(ix==r)].mean() for r in rr])
            return dict(rate=float(vals.mean()),interval=ci(bootstrap(len(rr))@vals/len(rr)),rooms=len(rr),pairs=int(mask.sum()))
        assignment[k]=dict(all=acc(None),modes=[acc(j) for j in range(4)])
    byroom={str(name):{k:float(o[rid==j].mean()) for k,o in outcomes.items()} for j,name in enumerate(d['names'])}
    return dict(points=out,first=overall,covered_only=metrics(covered),motion=m,contrasts=tests,swap=swap(),
                assignment=assignment,per_room_raw=byroom,n=len(y),n_covered=int(covered.sum()),
                raw={k:float(t.mean()) for k,t in outcomes.items()})

def main():
    torch.set_num_threads(3)
    d=dict(np.load(OUT/'new.npz'))
    assert not (OUT/'scores.json').exists()
    s,pick=inference(d)
    geo,details=geometry(d)
    m=ranking(d,s,pick)
    m['physical']=geo
    placement=geo['floor']['ci'][0]>0 and m['contrasts']['top3-old_top3']['delta']>=-.05
    plant=m['assignment']['plant']['all']
    control=plant['rate']>=.70 and plant['interval'][0]>.50
    radio=control and all(m['contrasts']['natural-'+k]['delta']>=.03 and
                         m['contrasts']['natural-'+k]['interval'][0]>0 for k in ['map','shuffled'])
    m['passed']=dict(placement=bool(placement),control=bool(control),radio=bool(radio))
    with (OUT/'decisions.npz').open('xb') as f:
        np.savez_compressed(f,**pick,**{'rf_'+k:v for k,v in s.items()},geometry=details)
    save(OUT/'scores.json',m)
    print(m['passed'],m['first'],geo,m['contrasts'],flush=True)
    for k in s:print(k,m['assignment'][k]['all'])
if __name__=='__main__':main()
