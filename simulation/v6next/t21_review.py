"""Read-only replay diagnostics for the T20 external review and T21 paired set."""
import sys
import numpy as np
import torch
import t21_fit as c
from t21_fit import u,m,t,s,load,OUT,save,reorder,probabilities,features
from t17_eval import compare

def audit(base,root,part,dual):
    gaps=[];same=[];diff=[];tx=[]
    for r in t.w.read(root/(part+'.json')):
        n=r['name']
        with np.load((base/'bend' if dual else base)/(n+'_trip.npz')) as a:
            p=a['poses']
            assert p.shape==(3,2)
            if dual:
                pos=np.array([*p,2*p[1]-p[2],p[2],p[2]])
                traces=[]
                for k,idx in zip(u.ROUTES,([0,1,2],[3,1,2],[4,5,2])):
                    with np.load(base/k/(n+'_trip.npz')) as b,np.load(base/k/(n+'_radio.npz')) as x:
                        diff.append(float(abs(pos[idx]-b['poses']).max()))
                        traces.append(x['clean'])
                same.append(np.array_equal(traces[1][0],traces[2][0]))
                assert np.array_equal(traces[0][1:],traces[1][1:])
                assert np.array_equal(traces[0][2],traces[2][2])
                tx.append(np.linalg.norm(pos[[0,3,4]]-a['tx'],axis=-1))
            q=a['paths'][:,-50:]
            v=q-p[2]
            unit=v/np.linalg.norm(v,axis=-1,keepdims=True)
            angle=np.rad2deg(np.arccos((unit[::2]*unit[1::2]).sum(-1).clip(-1,1)))
            def gap(x):return abs(np.diff(np.linalg.norm(q-x,axis=-1),axis=0)[::2])
            gaps.extend(np.stack([gap(p[2]),gap(a['tx']),-angle],-1))
    x=np.array(gaps)
    result={}
    if dual:
        assert max(diff)<1e-8
        result.update(max_pose_error=max(diff),identical_first=sum(same),median_first_to_tx=np.median(tx,0).tolist())
    for k,a in [('label',x[:,-1]),('mean',x.mean(1)),('placement',x[:,0])]:
        good=(a<=[.50001,.50001,-89.999]).all(1)
        result[k]=dict(pairs=len(good),pass_n=int(good.sum()),max_gaps=a[:,:2].max(0).tolist())
    return result,good.repeat(2)

def review():
    out={}
    for part in ('val','test'):out[part]=audit(u.BASE,u.OUT,part,True)[0]
    a=np.load(u.OUT/'test_predictions.npz')
    n=len(a['bend_target'])//8
    ix=(np.random.default_rng(2020).integers(n,size=(5000,n,1))*8+np.arange(8)).reshape(5000,-1)
    def effect(k):
        return (a[k+'_T20_dist'][:,0]<2).astype(float)-(a[k+'_early_dist'][:,0]<2)
    for other in ('line','stay'):out['early_effect_bend_minus_'+other]=compare(effect('bend'),effect(other),ix,'first')
    save('T20_audit.json',out)
    print(out)

@torch.no_grad()
def sensitivity():
    assert c.lock()==t.w.read(OUT/'lock.json')
    result,mask=audit(c.BASE,OUT,'matched',False)
    a=np.load(OUT/'matched_predictions.npz')
    z=c.data('matched')
    blind=s.blind(z)
    states=load(OUT/'weights.pt')
    cfg=t.w.read(OUT/'choice.json')['policy']
    ix=(np.random.default_rng(2121).integers(16,size=(5000,16,1))*8+np.arange(8)).reshape(5000,-1)
    for mode,sl in [('all',slice(None)),('last',slice(2,3)),('early',slice(0,2))]:
        v=dict(blind)
        for k in ('feat','radio'):
            v[k]=blind[k].clone()
            v[k][:,sl]=blind[k][torch.arange(len(mask))^1,sl]
        ids,h=features(s.inputs(v)[0])
        new=reorder(ids,probabilities(states,h),cfg)
        for key,pick in [('T19',ids),('T21',new)]:
            if mode=='all':assert np.array_equal(pick.numpy(),a[key+'_partner_ids'])
            swapped=c.error(pick,z['target'][:,-1])[:,0].numpy()<2
            full=a[key+'_full_dist'][:,0]<2
            result[key+'_'+mode]=dict(first=compare(full,swapped,ix,'first'),
                restricted_gain=float(full[mask].mean()-swapped[mask].mean()) if mask.any() else None)
    save('timing.json',result)
    print(result)

if __name__=='__main__':
    torch.set_num_threads(3)
    if sys.argv[1]=='review':review()
    else:sensitivity()
