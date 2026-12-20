"""Transfer 13. Rank search cells on frozen T12 features. No new rendering."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import t12_eval as ev
from models import walk_sensing as ws
from models.funnel import contains
from models.walk_search import XY

OUT=ev.OUT.parent/'transfer_13'
GRID=torch.tensor(XY)
AREA=.36

def data(part):
    z=ev.split(ev.t.features(part),True)
    with torch.no_grad():
        logits=torch.stack([net(*(z[k] for k in ev.t.KEYS))[0][:,-1] for net in ev.load()]).mean(0)
        picks,p=ev.ts.load_decoder()(logits,z['valid'][:,-1])
    y=z['target'][:,-1]
    b=z['base'][:,-1]
    v=z['valid'][:,-1]
    r=z['radio'][:,-1]
    tx=z['tx'][:,-1]
    x=torch.stack([((b+6)/3).clamp(-2,2),v,r.clamp(-4,4),((logits+6)/3).clamp(-2,2),
                   GRID.norm(dim=-1).expand_as(v)/5,(GRID-tx[:,None]).norm(dim=-1)/5],-1)
    return x.clone(),p.clone(),picks.clone(),y.clone(),v.clone()

def model():
    return nn.Sequential(nn.Linear(6,20),nn.SiLU(),nn.Linear(20,12),nn.SiLU(),nn.Linear(12,1))

def fit():
    x,p,_,y,_=data('train')
    target=(-torch.cdist(y,GRID).square()/.55).softmax(1)
    models=[]
    for seed in (131,132,133):
        torch.manual_seed(seed)
        net=model()
        opt=torch.optim.AdamW(net.parameters(),lr=.012)
        for _ in range(120):
            idx=torch.randint(len(x),(48,))
            z=net(x[idx]).squeeze(-1)
            loss=-(target[idx]*z.log_softmax(1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        models.append(net.state_dict())
    torch.save(models,OUT/'rank.pt')

def interval(diff):
    a=diff.astype(float).reshape(-1,ev.N).mean(1)
    rng=np.random.default_rng(130)
    draws=rng.choice(a,(10000,len(a))).mean(1)
    return [float(a.mean()),*np.quantile(draws,[.025,.975]).tolist()]

@torch.no_grad()
def evaluate(part):
    x,p,picks,y,v=data(part)
    nets=[]
    for state in torch.load(OUT/'rank.pt',map_location='cpu',weights_only=True):
        net=model()
        net.load_state_dict(state)
        nets.append(net.eval())
    score=torch.stack([net(x).squeeze(-1) for net in nets]).mean(0)
    sectors=[ws.sector(h,XY[i]) for h,i in zip(p.numpy(),picks[:,0].numpy())]
    area=np.array([np.deg2rad(f['width_deg'])*(f['far']**2-f['near']**2)/2 for f in sectors])
    base=np.array([contains(f,np.zeros(2),pt) for f,pt in zip(sectors,y.numpy())])
    cells=np.floor(y.numpy()/.6+12).astype(int)
    assert ((cells>=0)&(cells<24)).all()
    flat=cells[:,1]*24+cells[:,0]
    result=dict(n=len(y),area=float(area.mean()),sector=float(base.mean()),
                capped=float(np.mean([f['width_deg']>=150 for f in sectors])))
    masks={}
    for name,s in [('T12',p),('T13',score)]:
        ranks=s.argsort(descending=True).argsort().numpy()
        hit=ranks[np.arange(len(y)),flat]<np.floor(.7*area/AREA)
        result[name]=dict(hit=float(hit.mean()),delta=interval(hit*1-base))
        masks[name]=hit
        idx,_=ev.ts.load_decoder()(s if name=='T13' else p.log(),v)
        dist=np.linalg.norm(XY[idx.numpy()]-y.numpy()[:,None],axis=-1)
        result[name].update(first=float((dist[:,0]<2).mean()),all_three=float((dist.min(1)<2).mean()),
                            median=float(np.median(dist[:,0])),p90=float(np.percentile(dist[:,0],90)))
    result['focus_area']=float((np.floor(.7*area/AREA)*AREA).mean())
    result['rank_gain']=interval(masks['T13']*1-masks['T12'])
    np.savez_compressed(OUT/(part+'.npz'),learned=score.numpy(),original=p.numpy(),target=y.numpy(),area=area,sector=base,**masks)
    (OUT/(part+'.json')).write_text(json.dumps(result,indent=2))
    print(part,result)

if __name__=='__main__':
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True)
    fit()
    evaluate('val')
    evaluate('test')
