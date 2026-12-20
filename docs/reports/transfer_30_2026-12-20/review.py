"""Post-lock, pre-outcome reviewer diagnostics. No changes to primary scorer."""
import audit,controls
from t30_select import *
import t30_eval as ev
from unittest.mock import patch
from t17_eval import compare
from t26_fit import s,encode,registered

def count_rule(ids,fs,m,include=False):
    c,allowed=pool(ids,fs)
    if not include:allowed[:,0]=False
    pts=XY[c].astype(float)
    center=(pts*allowed[:,:,None]).sum(1)/allowed.sum(1).clip(min=1)[:,None]
    allowed[:,0]=False
    delta=np.linalg.norm(center-pts[:,0],axis=1)
    order=np.argsort(-np.where(allowed.any(1),delta,-np.inf),kind='stable')[:m]
    j=np.where(allowed,np.linalg.norm(pts,axis=2),np.inf).argmin(1)
    first=ids[:,0].copy()
    first[order]=c[order,j[order]]
    q=reorder(ids,first)
    assert (q[:,0]!=ids[:,0]).sum()==m
    ev.verify(ids,q,fs)
    return q

def neural(d,sig,m,cfg):
    utility=sig['tail']+.25*sig['dist']+cfg[0]*sig['aux']-cfg[3]*sig['std']
    value=np.where(d['allowed'],utility,-np.inf)
    value[:,0]=-np.inf
    j=value.argmax(1)
    order=np.argsort(-value.max(1),kind='stable')[:m]
    first=d['ids'][:,0].copy()
    first[order]=d['candidates'][order,j[order]]
    assert (first!=d['ids'][:,0]).sum()==m
    return reorder(d['ids'],first)

def preserve(ids,first,integer=False):
    grid=np.stack(np.unravel_index(np.arange(576),(24,24)),axis=1)
    gap=((grid[first,None]-grid[ids[:,1:]])**2).sum(2)
    drop=1+gap.argmin(1)
    if integer:drop=np.where(gap.min(1)<9,drop,0)
    drop=np.where(first==ids[:,0],0,drop)
    q=ids.copy()
    q[np.arange(len(ids)),drop]=ids[:,0]
    q[:,0]=first
    assert (np.diff(np.sort(q),axis=1)>0).all()
    return q

def review(ids,fs,q,y,ok,extras=None):
    i=np.arange(len(ids))
    moved=q[:,0]!=ids[:,0];m=int(moved.sum())
    shift=(np.linalg.norm(XY[q[:,0]].astype(float),axis=1)-np.linalg.norm(XY[ids[:,0]].astype(float),axis=1))
    alt=count_rule(ids,fs,m)
    controls_by_name=dict(baseline=ids,geometry_rule=alt,with_incumbent=count_rule(ids,fs,m,True),
                          preserve=preserve(ids,q[:,0]),integer_backup=preserve(ids,q[:,0],True))
    controls_by_name.update(extras or {})
    a=scores(q,y,ok)
    ix=(np.random.default_rng(3030).integers(len(i)//8,size=(5000,len(i)//8,1))*8+np.arange(8)).reshape(5000,len(i))
    report=dict(n=len(i),switched=m,inward=int((shift<0).sum()),median_shift=float(np.median(shift[moved])) if m else None,
                lost_incumbent=int((~(q==ids[:,:1]).any(1)).sum()),full=stats(a))
    for k,v in controls_by_name.items():
        b=scores(v,y,ok)
        delta={key:compare(a[key],b[key],ix,key) for key in ('over6','first','valid_hit','valid','any3','clear_hit','median','p90')}
        report[k]=dict(scores=stats(b),delta=delta,different_first=int((q[:,0]!=v[:,0]).sum()),
                       moves=int((ids[:,0]!=v[:,0]).sum()),different_sets=int((np.sort(q)!=np.sort(v)).any(1).sum()))
    print('n, switches, inward',len(i),m,report['inward'],'T30 minus geometry',report['geometry_rule']['delta'])
    return report

def validation():
    ds=[development('train'),development('val')]
    cfg=t.w.read(OUT/'selected.json')['full']['policy']
    qs=[choose(d,signals(pred),cfg)[0] for d,pred in zip(ds,[cross_predictions('full'),infer(ds[1],'full')])]
    v=ds[1]
    x,_=choose(v,signals(infer(v,'full')),t.w.read(OUT/'choice.json')['full']['policy'])
    print('Original 16-layout review')
    old=review(v['ids'],v['sector'],x,v['y'],v['ok'])
    print('80-layout selection')
    ids,sector,y,ok=[np.concatenate([a[k] for a in ds]) for k in ('ids','sector','y','ok')]
    r=review(ids,sector,np.concatenate(qs),y,ok)
    save('review_development.json',dict(initial=old,combined=r))

def integer_pool(ids,fs):
    cells=np.stack(np.unravel_index(np.arange(576),(24,24)),axis=1)
    far=((cells[None]-cells[ids[:,0],None])**2).sum(2)>=16
    mask=covered(np.repeat(fs,len(XY),axis=0),np.tile(XY.astype(float),(len(ids),1))).reshape(len(ids),-1)&far
    counts=mask.sum(1)
    c=np.broadcast_to(ids[:,:1],(len(ids),counts.max()+1)).copy()
    for i,n in enumerate(counts):c[i,1:n+1]=np.flatnonzero(mask[i])
    return c,np.arange(c.shape[1])[None]<=counts[:,None]

@torch.no_grad()
def fresh(part):
    assert ev.hashes()==t.w.read(OUT/'lock.json')
    with np.load(OUT/(part+'_predictions.npz')) as pack:b=dict(pack)
    with patch.object(s,'BASE',BASE),patch.object(s,'OUT',OUT):obs=s.data(part)
    z=s.blind(obs)
    scan=registered(z['scan'],z['tx'][:,-1:]-z['tx'])
    x,ids,_=encode(tf.t19(z),scan)
    p=predict(x)
    d=inputs(x,ids,p)
    assert np.array_equal(d['sector'],b['sector'])
    cfg=t.w.read(OUT/'selected.json')['full']['policy']
    m=int((b['ids'][:,0]!=b['full'][:,0]).sum())
    extras={kind:neural(d,signals(fn(d,kind)),m,cfg) for kind,fn in
            [('geometry',controls.infer),('expanded',controls.infer),('full_rank',lambda d,k:infer(d,'full'))]}
    with patch('t30_fit.pool',integer_pool):
        corrected=inputs(x,ids,p)
    newfirst=choose(corrected,signals(infer(corrected,'full')),cfg)[0][:,0]
    extras['integer']=preserve(b['ids'],newfirst,True)
    report=review(b['ids'],b['sector'],b['full'],b['target'],b['ok'],extras)
    report['extra_integer_candidates']=int(corrected['allowed'].sum()-d['allowed'].sum())
    original=ev.prev.prev.ref.funnels(p,x,ids)['single']
    report['outside_historical_sector']=int((~audit.inside(original,XY[b['full'][:,0]].astype(float))).sum())
    report['incumbent_outside_historical_sector']=int((~audit.inside(original,XY[b['ids'][:,0]].astype(float))).sum())
    report['sector_boundary_membership_changes']=int((covered(original,b['target'])!=covered(b['sector'],b['target'])).sum())
    report['partner_switch_count']=int((b['fixed_full'][:,0]!=b['ids'][:,0]).sum())
    report['partner_changed_first']=int((b['fixed_full'][:,0]!=b['full'][:,0]).sum())
    save('review_'+part+'.json',report)
    np.savez_compressed(OUT/('review_'+part+'.npz'),geometry_rule=count_rule(b['ids'],b['sector'],m),**extras)
if __name__=='__main__':
    torch.set_num_threads(3)
    if sys.argv[1]=='dev':validation()
    else:fresh(sys.argv[1])
