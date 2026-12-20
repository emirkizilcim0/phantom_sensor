"""Fit two scan-only heads and a distance-only control with no Wi-Fi test access."""
import torch
from torch.nn import functional as F
import numpy as np
import json
import t23_features as tf
from t24_views import OUT,BASE,truth,g
from models.human_feasibility import HumanFeasibility
from t17_eval import load,auc
from t19_fit import t

def save(k,o):
    (OUT/k).write_text(json.dumps(o,indent=2,default=float,allow_nan=False))

def registered(scan,pose):
    grid=t.GRID.reshape(1,1,24,24,2)-pose[:,:,None,None]
    return F.grid_sample(scan.flatten(0,1),grid.flatten(0,1)/6.9,align_corners=True).view(-1,6,24,24)

def views():
    z=np.load(BASE/'views.npz')
    assert list(z['names'])==[r['name'] for r in t.w.read(g.OUT/'train.json')]
    a=torch.tensor(np.stack([t.ev.t.tr.t.s.scan(r,'view24_'+str(j)) for j,r in enumerate(z['ranges'].reshape(-1,360))]))
    x=registered(F.avg_pool2d(a,4).view(-1,3,2,24,24),torch.tensor(z['pose']).float())
    return x,torch.tensor(z['truth']).float()

def old(part):
    scans=[];y=[];items=[]
    for row in t.w.read(g.OUT/(part+'.json')):
        name=row['name']
        a=torch.load(tf.FEAT/(name+'.pt'),map_location='cpu',weights_only=False)
        z=a['z']['moving_causal']
        scans.append(registered(z['scan'][:1],z['tx'][:1,-1:]-z['tx'][:1]))
        with np.load(g.BASE/(name+'.npz')) as b:
            tag=truth(b['origin'],b['res'],b['clear'],b['s'])
            assert np.array_equal(tag[1],a['ok'].numpy())
        y.append(tag)
        items.append((a['labels']['moving'][:,-1],a['t19']['moving_causal'],row['kind']))
    return torch.cat(scans),torch.tensor(np.stack(y)).float(),items

def objective(pred,y):
    return F.binary_cross_entropy_with_logits(pred,y)

def fit(x,y,v,w,radial):
    states=[]
    for seed in ([2401] if radial else [2401,2411,2421]):
        torch.manual_seed(seed)
        net=HumanFeasibility(radial).to(x.device)
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.015)
        rng=np.random.default_rng(seed)
        best=float('inf')
        for step in range(1,801):
            idx=torch.randint(len(x),(48,),device=x.device)
            z=torch.cat([x[idx],y[idx].view(-1,2,24,24)],1)
            for dim in (-1,-2):
                if rng.random()<.5:z=z.flip(dim)
            if rng.random()<.5:z=z.transpose(-1,-2)
            loss=objective(net(z[:,:6]),z[:,6:].flatten(2))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step%50==0:
                with torch.no_grad():score=objective(net(v),w).item()
                if score<best:
                    best=score;epoch=step
                    state={k:a.detach().cpu().clone() for k,a in net.state_dict().items()}
        print('radial' if radial else 'scan',seed,epoch,best,flush=True)
        states.append(state)
    return states

@torch.no_grad()
def predict(states,x,radial=False):
    preds=[]
    for st in states['radial' if radial else 'scan']:
        net=HumanFeasibility(radial)
        net.load_state_dict(st)
        preds.append(net.eval()(x).sigmoid())
    return torch.stack(preds).mean(0)

def quality(p,y):
    r={}
    for j,name in enumerate(('boundary','clear')):
        a=p[:,j].flatten().numpy();b=y[:,j].flatten().numpy().astype(bool)
        # Rank statistic with average ties, avoiding quadratic pair arrays.
        from scipy.stats import rankdata
        n=b.sum()
        r[name]=dict(auc=(rankdata(a)[b].sum()-n*(n+1)/2)/(n*(len(b)-n)),brier=((a-b)**2).mean())
    return r

if __name__=='__main__':
    torch.set_num_threads(3)
    assert not (OUT/'weights.pt').exists()
    x,y=views()
    a,b,_=old('train')
    v,w,_=old('val')
    args=[q.to(t.DEVICE) for q in (torch.cat([x,a]),torch.cat([y,b]),v,w)]
    print(t.DEVICE,len(args[0]),flush=True)
    states={k:fit(*args,k=='radial') for k in ('scan','radial')}
    torch.save(states,OUT/'weights.pt')
    report={k:quality(predict(states,v,k=='radial'),w) for k in states}
    print(report)
    save('val_quality.json',report)
