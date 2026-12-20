"""Locked fallback evaluation and explicitly privileged diagnostics."""
import numpy as np
import torch
import t18_fit as h
from t18_fit import s,t,f,N,OUT
from t17_eval import compare,stat,load,measure

def predictors(z,states,cfg):
    x,w,pairs=s.inputs(z)
    dec=t.ts.load_decoder()
    p17=s.ensemble(load(s.OUT/'models.pt'),x)
    picks=s.resolve(p17,dec,w,pairs['T14'],t.w.read(s.OUT/'choice.json'))[0]
    methods={k:v[0] for k,v in pairs.items()}
    methods['T17']=picks
    methods['T18']=h.apply(x,pairs['T14'],states,cfg)
    methods['no_penalty']=h.apply(x,pairs['T14'],states,cfg,True)
    methods['map']=f.expert(z,'map')[0][0]
    donor=dict(z)
    for k in ('radio','feat'):
        v=z[k]
        donor[k]=v.reshape(-1,N,3,v.shape[-1]).roll(1,1).reshape_as(v)
    dx,_,dp=s.inputs(donor)
    methods['shuffled']=h.apply(dx,dp['T14'],states,cfg)
    methods['shuffled_alternatives']=h.apply(dx,(pairs['T14'][0],dp['T14'][1]),states,cfg)
    assert torch.equal(methods['T18'][:,0],methods['T14'][:,0])
    return methods,pairs['T14'][1],w

def diagnosis(z,methods,heat,warn):
    # Only called after all predictions are fixed. The diagnostic pool is not a predictor.
    grid=t.GRID
    y=z['target'][:,-1]
    d=(grid-y[:,None]).norm(dim=-1)
    primary=methods['T14']
    dist=d.gather(1,primary)
    severe=dist[:,0]>6
    blind=dist.min(1).values>=2
    room=primary.reshape(-1,N,3)
    other=torch.stack([room.roll(i,1) for i in range(1,N)],2).reshape(len(y),-1)
    pool=(d.gather(1,other)<2).any(1)
    same=torch.cat([methods[k] for k in ('T12','T14','T15','T17','T18')],1)
    any_model=(d.gather(1,same)<2).any(1)
    # Compare local mass, not exact-cell rank, because scoring allows 2 m error.
    mass=(heat*(d<2)).sum(1)
    density=t.ts.load_decoder().cover(heat)
    near=(density.masked_fill(d>=2,-1)).max(1).values
    ratio=near/density.max(1).values.clamp_min(1.e-9)
    move=(z['target']-z['tx']).diff(dim=1).norm(dim=-1).sum(1)
    travel=(y-z['tx'][:,-1]).norm(dim=-1)
    offsets=(grid[primary[:,0]]-y).norm(dim=1)
    values={}
    for key,mask in [('hit',dist[:,0]<2),('large',severe),('all_missed',blind),
                      ('near_robot',y.norm(dim=1)<4),('far_robot',y.norm(dim=1)>=4),
                      ('near_tx',travel<4),('far_tx',travel>=4),('lower_motion',move<3),
                      ('higher_motion',move>=3),('warn',warn),('unflagged',~warn)]:
        if not mask.any():continue
        values[key]=dict(n=int(mask.sum()),over6=float(severe[mask].float().mean()),
            first=float((offsets[mask]<2).float().mean()),mass=float(mass[mask].median()),
            best_relative_mass=float(ratio[mask].median()),alternative_pool=int(pool[mask].sum()),
            expert_union=int(any_model[mask].sum()),median_range=float(y.norm(dim=1)[mask].median()),
            warned=int(warn[mask].sum()),recover14=int((dist[mask,1:].min(1).values<2).sum()),
            recover18=int((d.gather(1,methods['T18'])[mask,1:].min(1).values<2).sum()))
    return values

@torch.no_grad()
def evaluate(z,states,cfg):
    methods,p,warn=predictors(s.blind(z),states,cfg)
    y=z['target'][:,-1].numpy()
    n=len(y)//N
    ix=(np.random.default_rng(1818).integers(n,size=(5000,n,1))*N+np.arange(N)).reshape(5000,-1)
    scores={};rows={};arrays=dict(target=y,heat=p.numpy(),warn=warn.numpy())
    for name,picks in methods.items():
        assert (picks.sort(1).values.diff(dim=1)>0).all()
        pt=t.XY[picks.numpy()]
        d=np.linalg.norm(pt-y[:,None],axis=-1)
        valid=z['ok'].gather(1,picks).numpy()
        conn=z['connected'].gather(1,picks).numpy()
        row=measure(d,valid,conn)
        delta=pt[:,[0,0,1]]-pt[:,[1,2,2]]
        separation=np.linalg.norm(delta,axis=2)
        row.update(any2=d[:,:2].min(1)<2,best=d.min(1),near_duplicate=(separation<2).any(1),
                   alt_valid=valid[:,1:].mean(1),hit2=(d[:,0]>=2)&(d[:,1]<2),
                   hit3=(d[:,:2].min(1)>=2)&(d[:,2]<2))
        scores[name]={k:stat('median' if k=='best' else k,v) for k,v in row.items()}
        scores[name].update(cumulative=[int((d[:,:j].min(1)<2).sum()) for j in (1,2,3)],
                            best_p90=np.percentile(d.min(1),90))
        rows[name]=row
        arrays.update({name+'_ids':picks.numpy(),name+'_dist':d,name+'_valid':valid})
    delta={name:{k:compare(rows['T18'][k],v,ix,'median' if k=='best' else k) for k,v in row.items()}
           for name,row in rows.items() if name!='T18'}
    ref=delta['T14']
    pass_rule=ref['any3'][0]>=.05 and ref['any3'][1]>0 and min(ref['any2'][0],ref['clear_hit'][0])>=-.02
    report=dict(buildings=n,walks=len(y),scores=scores,delta=delta,passed=bool(pass_rule),
                diagnosis=diagnosis(z,methods,p,warn))
    return report,arrays

if __name__=='__main__':
    torch.set_num_threads(3)
    h.verify()
    assert h.lock()==t.w.read(OUT/'lock.json')
    assert not (OUT/'test_report.json').exists()
    report,arrays=evaluate(h.data('test'),load(OUT/'models.pt'),t.w.read(OUT/'choice.json'))
    np.savez_compressed(OUT/'test_predictions.npz',**arrays)
    h.save('test_report.json',report)
    print(report['scores']['T18'],report['passed'])
