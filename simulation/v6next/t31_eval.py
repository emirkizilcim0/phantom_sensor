"""Frozen, common-time evaluation. Collect the optional feature only after the action."""
import hashlib
import t30_eval as previous
from t31_policy import *
from t17_eval import compare

def hashes():
    root=Path(__file__).resolve().parents[2]
    old=previous.hashes()
    assert old==t.w.read(previous.OUT/'lock.json')
    files=list(Path(__file__).parent.glob('t31_*.py'))+[root/'models/funnel_revisit.py']
    files+=[OUT/k for k in ('PLAN.md','train.json','val.json','risk.pt','risk_cross.npy',
                            'correct.pt','correction.json','policy.pt','policy.json','risk_val.json')]
    files+=list(OUT.glob('cross*.npz'))
    return dict(old,**{f.relative_to(root).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in files})

def interval(value,draws):
    return [float(value),*np.percentile(draws,[2.5,97.5]).tolist()]

def auc_ci(y,p,group):
    g=group.shape[1]
    a=p[:,None];b=p[None,:]
    mat=(((a>b)+.5*(a==b))*y[:,None]*(~y)[None,:]).reshape(g,8,g,8).sum((1,3))
    counts=np.eye(g)[group].sum(1)
    pos=counts@y.reshape(g,8).sum(1)
    good=(pos>0)&(pos<len(y))
    wins=((counts@mat)*counts).sum(1)
    assert np.isclose(mat.sum()/y.sum()/(~y).sum(),auc(y,p))
    return interval(auc(y,p),wins[good]/pos[good]/(len(y)-pos[good]))

@torch.no_grad()
def replay(part):
    z,ok=observed(part)
    pre=before(z,part)
    r,score,take,skip=plan(pre,z['feat'])
    idx=np.flatnonzero(take)
    chosen={k:v.copy() for k,v in skip.items()}
    if len(idx):
        later=updated(subset(z,idx),extra(part,z,idx),np.arange(len(idx)))
        update=listen(subset(pre,idx),r[idx],later)
        for k in chosen:chosen[k][idx]=update[k]
    # Counterfactuals start here.
    n=len(r);ii=np.arange(n)
    donor=ii^1 if part=='matched' else ii//8*8+(ii+6)%8
    for k in ('tx','base','scan'):
        assert torch.equal(z[k],z[k][donor])
    def collect(pair):return listen(pre,r,updated(z,pair,ii))
    radio=extra(part,z)
    always=collect(radio)
    repeat=collect((z['radio'][:,2],z['feat'][:,2]))
    shuffled=collect(tuple(x[donor] for x in radio))
    expected=mixed(skip,always,take)
    for k,v in chosen.items():assert np.allclose(v,expected[k],atol=2.e-5)
    preds=dict(keep=dict(fs=pre['fs'],ids=pre['ids']),skip=skip,always=always,policy=chosen,
               repeat=mixed(skip,repeat,take),shuffle=mixed(skip,shuffled,take),
               always_repeat=repeat,always_shuffle=shuffled)
    truth=labels(part,ok)
    results={k:outcomes(v,truth) for k,v in preds.items()}
    for row in preds.values():
        assert (np.diff(np.sort(row['ids'],axis=1),axis=1)>0).all()
        assert np.max(area(row['fs'])-area(pre['fs']))<1.e-6
    y=~inside(pre['fs'],truth['now'])
    g=n//8
    group=np.random.default_rng(31031).integers(g,size=(5000,g))
    ix=(group[:,:,None]*8+np.arange(8)).reshape(len(group),-1)
    metrics={k:stats(v) for k,v in results.items()}
    changes={}
    for k in results:
        for base in ('keep','skip','always','repeat','shuffle','always_repeat','always_shuffle'):
            if (k,base) not in [('always','always_repeat'),('always','always_shuffle'),('always','skip'),
                                 ('skip','keep'),('always','keep')] and k!='policy':continue
            a,b=results[k],results[base]
            gains={m:compare(a[m],b[m],ix,m) for m in a}
            gains['rescued']=int((a['funnel']&~b['funnel']).sum())
            gains['harmed']=int((~a['funnel']&b['funnel']).sum())
            changes[k+'-'+base]=gains
    def mean(key):return results[key]['funnel'].astype(float)
    delta=mean('always')-mean('skip')
    expected_rate=mean('skip').mean()+take.mean()*delta.mean()
    random_gain=interval(mean('policy').mean()-expected_rate,
                         (take*delta)[ix].mean(1)-take[ix].mean(1)*delta[ix].mean(1))
    detector=report(y,r)
    detector['interval']=auc_ci(y,r,group)
    d=changes['policy-keep'];ci=detector['interval']
    gates=dict(detector=ci[0]>=.65 and ci[1]>.50,
               listening=bool(take.mean()<=.5 and random_gain[1]>0 and changes['policy-skip']['funnel'][0]>0),
               coverage=d['funnel'][0]>=.05 and d['funnel'][1]>0,
               precision=d['first'][0]>=0 and d['valid'][0]>=0 and d['over6'][0]<=0 and d['median'][0]<=0,
               matched_guard=d['funnel'][0]>=0 and d['first'][0]>=0 and d['over6'][0]<=0)
    result=dict(split=part,walks=n,buildings=g,detector=detector,listens=int(take.sum()),
                rate=float(take.mean()),seconds=float(4*take.mean()),metrics=metrics,changes=changes,
                area=float(area(pre['fs']).mean()),random_coverage=expected_rate,policy_minus_random=random_gain,
                actions=np.bincount(chosen['choice'],minlength=3).tolist(),gates=gates)
    arrays=dict(**truth,risk=r,score=score,take=take,donor=donor,xy=XY)
    for key,pred in preds.items():arrays.update({key+'_'+k:v for k,v in pred.items()})
    if part=='val':
        sel=t.w.read(OUT/'policy.json')['selection']
        assert sel['listens']==int(take.sum())
        for k,v in sel['metrics'].items():assert np.isclose(metrics['policy'][k],v)
    np.savez_compressed(OUT/f'{part}_predictions.npz',**arrays)
    save(part+'_report.json',result)
    print(part,detector,metrics['policy'],random_gain,gates,flush=True)

if __name__=='__main__':
    torch.set_num_threads(3)
    key=sys.argv[1]
    if key=='lock':
        assert not (OUT/'lock.json').exists()
        replay('val')
        save('lock.json',hashes())
    else:
        assert key in ('test','matched') and not (OUT/(key+'_report.json')).exists()
        assert hashes()==t.w.read(OUT/'lock.json')
        replay(key)
        assert hashes()==t.w.read(OUT/'lock.json')
