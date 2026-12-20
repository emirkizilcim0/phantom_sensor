"""Secondary validation-constrained fallback without refitting any model."""
import sys,hashlib
from pathlib import Path
import numpy as np
import torch
import t20_fit as u
from t20_fit import m,s,t,OUT,load
from t17_eval import measure,compare,stat

def signature():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),OUT/'lock.json',OUT/'FALLBACK_PLAN.md',OUT/'fallback_choice.json']}

def replace(old,new,mask):
    # Keep original alternatives when distinct from the replacement.
    picks=torch.cat([new[:,:1],old[:,1:],old[:,:1]],1)
    idx=torch.arange(4).expand_as(picks).clone()
    idx[:,1:].masked_fill_(picks[:,1:]==picks[:,:1],4)
    ids=picks.gather(1,idx.sort(1).values[:,:3])
    assert (ids.sort(1).values.diff(dim=1)>0).all()
    return torch.where(mask[:,None],ids,old)

@torch.no_grad()
def run(part):
    assert u.lock()==t.w.read(OUT/'lock.json')
    if part=='test':assert signature()==t.w.read(OUT/'fallback_lock.json')
    else:assert part=='val' and not (OUT/'fallback_lock.json').exists()
    z=u.data(part,'bend')
    x=s.inputs(s.blind(z))[0]
    weights=load(OUT/'weights.pt')
    pred=m.predict(weights,'joint',u.enhance(weights,x))
    with np.load(OUT/(part+'_predictions.npz')) as a:
        old=torch.from_numpy(a['bend_T19_ids'])
        new=torch.from_numpy(a['bend_T20_ids'])
    risk=pred[-1].gather(1,old[:,:1]).flatten()
    assert torch.equal(m.rank(pred,t.ts.load_decoder(),t.w.read(OUT/'choice.json')['params'])[0],new)
    def score(ids):
        d=(t.GRID[ids]-z['target'][:,-1,None]).norm(dim=-1).numpy()
        return measure(d,z['ok'].gather(1,ids).numpy(),z['connected'].gather(1,ids).numpy())
    ref=score(old)
    summary=lambda r:{k:float(stat(k,v)) for k,v in r.items()}
    if part=='val':
        prev=summary(ref)
        trials=[]
        for i in range(13):
            cut=float(torch.quantile(risk,1-i*.05))
            r=summary(score(replace(old,new,risk>cut)))
            if min(r[k]-prev[k] for k in ('first','any3','clear_hit'))>=-.02:
                trials.append((r['p90'],r['over6'],i,cut))
        cut=min(trials)[-1]
        u.save('fallback_choice.json',dict(cut=cut,trials=trials))
        u.save('fallback_lock.json',signature())
    cut=t.w.read(OUT/'fallback_choice.json')['cut']
    picks=replace(old,new,risk>cut)
    vals=score(picks)
    n=len(old)//8
    ix=(np.random.default_rng(2020).integers(n,size=(5000,n,1))*8+np.arange(8)).reshape(5000,-1)
    report=dict(switched=int((picks[:,0]!=old[:,0]).sum()),scores=summary(vals),
        delta={k:compare(v,ref[k],ix,k) for k,v in vals.items()})
    u.save('fallback_'+part+'.json',report)
    np.savez_compressed(OUT/('fallback_'+part+'.npz'),picks=picks.numpy(),risk=risk.numpy())
    print(report['switched'],report['scores'])
if __name__=='__main__':
    torch.set_num_threads(3)
    run(sys.argv[1])
