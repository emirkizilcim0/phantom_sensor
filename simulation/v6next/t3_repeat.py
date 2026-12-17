"""Independent map replication on additional development buildings. No model selection."""
import numpy as np
import torch
from t3_more import MORE
from t3_infer import Searcher
from t3_search import TL,OUT,save,read
from t3_audit import stats,sidew

def measures(p,y):
    m=stats(p[:,0],y,sidew(y))
    m['top3']=float(np.average((np.linalg.norm(p-y[:,None],axis=2)<2).any(1),weights=sidew(y)))
    return m

def comp(p,y,ix):
    rng=np.random.default_rng(3723)
    m=len(np.unique(ix))
    indices=[np.flatnonzero(ix==i) for i in range(m)]
    samples=[]
    for _ in range(4000):
        j=np.concatenate([indices[i] for i in rng.integers(m,size=m)])
        t=y[j]
        w=sidew(t)
        wm=[]
        for e in p:
            d=e[j]
            wm.append([np.average(a,weights=w) for a in [d[:,0]<2,d.min(1)<2,d[:,0]>5]])
        samples.append(wm)
    s=np.array(samples)
    ci=lambda a,b:np.percentile(s[:,a]-s[:,b],[2.5,97.5],axis=0).T.tolist()
    return dict(map_old=ci(1,0),risk_old=ci(2,0),risk_map=ci(2,1))

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    assert not (MORE/'scores.json').exists()
    w=read(MORE/'manifest.json')
    old=TL.MH(use_csi=False)
    old.load_state_dict(torch.load(TL.T2.CACHE/'ckpt/DIV5_nocsi/best.pt',weights_only=True,map_location='cpu')['state'])
    old.eval()
    model=Searcher()
    safe=Searcher(True)
    pp=[];yy=[];rr=[]
    for j,(name,r) in enumerate(w.items()):
        m=np.load(MORE/f'maps_{name}.npz')['DIV5']
        cx=r['stops']['c'][0]
        t=r['routes']['DIV5']
        geo=np.array([[*r['stops'][k],*r['tx'],1.,s['k1']/6000] for k,s in zip(t['stops'],t['windows'])])
        geo[:,[0,2]]-=2
        o=old(torch.zeros(1,5,250,52),torch.tensor(geo,dtype=torch.float32)[None],torch.tensor(m).float()[None],torch.ones(1,5))
        prior=o['hyp_xy'][0,o['hyp_logit'][0].argsort(descending=True)].numpy()
        v=np.stack([prior,model(m[-1,:2],cx)-TL.SHIFT,safe(m[-1,:2],cx)-TL.SHIFT])
        yy.extend(np.array(r['positions'])-TL.SHIFT)
        pp.extend([v]*r['n'])
        rr.extend([j]*r['n'])
    p=np.array(pp).transpose(1,0,2,3)
    y=np.array(yy);ix=np.array(rr)
    assert np.isfinite(p).all()
    np.savez_compressed(MORE/'predictions.npz',target=y,room=ix,p=p)
    scores={name:measures(a,y) for name,a in zip(['old','map','risk'],p)}
    scores['sites']=len(y)
    scores['ci']=comp(np.linalg.norm(p-y[None,:,None],axis=-1),y,ix)
    print(scores)
    save(MORE/'scores.json',scores)

if __name__=='__main__':main()
