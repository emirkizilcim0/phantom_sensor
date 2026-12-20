"""Once-only evaluation on the same walk and the same timestamp for all controls."""
import torch
import numpy as np
import t16_fit as u
from t16_fit import t,OUT,N

def metrics(dist,clear):
    return dict(n=len(dist),median=np.median(dist[:,0]),p90=np.percentile(dist[:,0],90),
        first=(dist[:,0]<2).mean(),any3=(dist.min(1)<2).mean(),within1=(dist[:,0]<1).mean(),
        over6=(dist[:,0]>6).mean(),clear=clear.mean(),clear_hit=((dist<2)&clear).any(1).mean())

def contrast(a,b,subset,ix):
    # Preserve different counts of warnings per building. Never resample individual walks.
    def stat(x):
        return dict(first=(x[...,0]<2),any3=x.min(-1)<2,over6=x[...,0]>6,p90=x[...,0])
    ans={}
    keep=subset[ix]
    assert keep.any(1).all()
    for k,av in stat(a).items():
        bv=stat(b)[k]
        def compute(x):
            if k=='p90':
                return np.percentile(x[subset],90),np.nanpercentile(np.where(keep,x[ix],np.nan),90,axis=1)
            return x[subset].mean(),(x[ix]*keep).sum(1)/keep.sum(1)
        v,vb=compute(av);q,qb=compute(bv)
        ans[k]=[float(v-q),*np.percentile(vb-qb,[2.5,97.5]).tolist()]
    return ans

@torch.no_grad()
def evaluate(z,r,h,y,states,cfg):
    # Separate the inference path from both endpoints and clearance labels.
    blind={k:z[k] for k in t.KEYS}
    warn=u.warning(blind).numpy()
    dec=t.ts.load_decoder()
    def run(rd,ft):
        x,old,refresh=u.features(blind,rd,ft)
        learned=u.choose(u.predict(states,x),dec,cfg['config'])
        return dict(held=old,learned=learned,refresh=refresh)
    models=run(r,h)
    selected=cfg['selected']
    models['selected']=models[selected]
    def donor(v):
        return v.reshape(-1,N,v.shape[1]).roll(1,1).reshape_as(v)
    models['shuffled']=run(donor(r),donor(h))[selected]
    dup=run(blind['radio'][:,-1],blind['feat'][:,-1])
    assert torch.equal(dup['held'],dup['refresh'])
    models['repeat']=dup[selected]
    models['policy']=torch.where(torch.tensor(warn)[:,None],models['selected'],models['held'])
    models['immediate']=models['held']
    target=z['target'][:,-1].numpy()
    end=y.numpy()
    arrays=dict(warn=warn,initial=target,end=end)
    groups={'all_final':{},'flagged':{},'at_decision':{}}
    for name,pick in models.items():
        points=t.XY[pick.numpy()]
        clear=z['ok'].gather(1,pick).numpy()
        dist=np.linalg.norm(points-end[:,None],axis=-1)
        at=dist if name not in ('immediate','policy') else np.linalg.norm(points-target[:,None],axis=-1)
        if name=='policy':at=np.where(warn[:,None],dist,at)
        arrays[name+'_ids']=pick.numpy()
        arrays[name+'_final']=dist
        arrays[name+'_at']=at
        if name!='immediate':
            groups['all_final'][name]=metrics(dist,clear)
            groups['flagged'][name]=metrics(dist[warn],clear[warn])
        if name in ('immediate','policy','selected'):groups['at_decision'][name]=metrics(at,clear)
    n=len(warn)//N
    ix=(np.random.default_rng(1616).integers(n,size=(5000,n,1))*N+np.arange(N)).reshape(5000,-1)
    contrasts={name:contrast(arrays['selected_final'],arrays[name+'_final'],warn,ix)
               for name in ('held','repeat','shuffled')}
    immediate=contrast(arrays['policy_at'],arrays['immediate_at'],np.ones_like(warn),ix)
    passed=bool(contrasts['held']['first'][0]>=.05 and contrasts['held']['first'][1]>0
        and contrasts['shuffled']['first'][1]>0 and immediate['any3'][0]>=-.02 and immediate['p90'][0]<=0)
    report=dict(buildings=n,walks=len(warn),warnings=int(warn.sum()),warning_buildings=int(warn.reshape(-1,N).any(1).sum()),
        extra_seconds=4*warn.mean(),movement=np.median(np.linalg.norm(end-target,axis=1)),
        selected=selected,groups=groups,flagged_contrasts=contrasts,policy_vs_immediate=immediate,passed=passed)
    return report,arrays

if __name__=='__main__':
    torch.set_num_threads(3)
    u.verify()
    assert t.w.read(OUT/'lock.json')==u.lock()
    assert not (OUT/'test_report.json').exists()
    report,arrays=evaluate(*u.observations('test'),torch.load(OUT/'update.pt',map_location='cpu',weights_only=True),t.w.read(OUT/'decision.json'))
    np.savez_compressed(OUT/'test_predictions.npz',**arrays)
    u.save('test_report.json',report)
    print(report['warnings'],report['passed'])
