"""Exploratory post-test diagnostic. Only reorder T14's three centers using the T17 first-pick score."""
import torch
from torch.nn import functional as F
import numpy as np
from t17_eval import t,s,OUT,compare,load,N

@torch.no_grad()
def run():
    s.verify()
    assert s.lock()==t.w.read(OUT/'lock.json')
    z=s.data('test')
    x,_,pairs=s.inputs(s.blind(z))
    cfg=t.w.read(OUT/'choice.json')
    penalty,geometry=cfg['params']
    logits,clear,risk,hit,err=s.ensemble(load(OUT/'models.pt'),x)
    scores=t.ts.load_decoder().cover(logits.softmax(1)).clamp_min(1e-8).log()
    scores+=geometry*F.logsigmoid(clear)
    scores+=.25*F.logsigmoid(hit)-penalty*(risk.sigmoid()+.25*err)
    ids=pairs['T14'][0]
    saved=np.load(OUT/'test_predictions.npz')
    assert np.array_equal(scores.argmax(1).numpy(),saved['T17_ids'][:,0])
    assert np.array_equal(ids.numpy(),saved['T14_ids'])
    order=scores.gather(1,ids).argsort(1,descending=True)
    picks=ids.gather(1,order)
    assert torch.equal(picks.sort(1).values,ids.sort(1).values)
    metrics,d=t.measure(picks,z)
    old=saved['T14_d']
    assert np.allclose(d.min(1),old.min(1))
    ix=(np.random.default_rng(1744).integers(len(d)//N,size=(5000,len(d)//N,1))*N+np.arange(N)).reshape(5000,-1)
    diag=dict(changed=int((order[:,0]!=0).sum()),metrics=metrics,
              first=compare(d[:,0]<2,old[:,0]<2,ix,'first'),
              over6=compare(d[:,0]>6,old[:,0]>6,ix,'over6'),
              p90=compare(d[:,0],old[:,0],ix,'p90'))
    for model in ('T14','T17'):
        q=saved[model+'_d']
        diag[model+'_cumulative']=[int((q[:,:k].min(1)<2).sum()) for k in (1,2,3)]
    s.save('rerank_exploratory.json',diag)
    print(diag)
if __name__=='__main__':
    torch.set_num_threads(3)
    run()
