"""Fit multi-stop search using frozen Transfer 10 evidence, training endpoints and displacements."""
import sys,time,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import t11_train as tr
from t12_data import OUT,BASE,w,START,N
from models.mobile_search import MobileSearch
from models import temporal_search as ts
from models.walk_search import XY
KEYS=('base','valid','radio','feat','tx','times')
SEEDS=(1201,1251,1291)

def hashes():
    files=list(Path(__file__).parent.glob('t12*.py'))+[Path(__file__).parents[2]/'models/mobile_search.py',OUT/'PLAN.md',OUT/'models.pt',OUT/'train.json',OUT/'val.json',ts.HOME/'decode.pt']
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

@torch.inference_mode()
def features(part,draw=0,smoke=False):
    cache=BASE/f'features_{part}_{draw}.pt'
    if cache.exists() and not smoke:return torch.load(cache,map_location='cpu',weights_only=True)
    front=tr.Front().eval()
    rows=w.read(OUT/(part+'.json'))
    if smoke:rows=rows[:2]
    groups=[]
    for r in rows:
        name=r['name']
        a=np.load(BASE/f'{name}_trip.npz')
        x=np.load(BASE/f'{name}_radio.npz')
        z=np.load(BASE/f'{name}.npz')
        tx=a['tx']-a['poses']
        scans=torch.tensor(np.stack([tr.t.s.scan(v,name+str(k)) for k,v in enumerate(a['ranges'])]))
        prior,valid=front.map_features(scans)
        gen=np.random.default_rng([r['seed'],draw,121])
        raw=np.abs(x['clean']+.02*x['empty'].mean(-1)[:,:,None,None]*gen.standard_normal(x['clean'].shape,dtype=np.float32))
        ids=[0,1,2,2,2]
        expanded=torch.tensor(tx[ids],dtype=torch.float32)
        adj,f,trust=front.radio_features(prior[ids].repeat_interleave(N,0),torch.tensor(raw).flatten(0,1),expanded.repeat_interleave(N,0))
        # Only final-location clearance is needed for metrics. Never used for scoring.
        cell=np.floor((XY+a['poses'][2]-z['origin'])/z['res']).astype(int)
        j,i=cell.T
        h,l=z['clear'].shape
        ok=(i>=0)&(i<h)&(j>=0)&(j<l)
        ok[ok]=z['clear'][i[ok],j[ok]]>.30
        for order,poses in [([0,1,2],[0,1,2]),([3,4,2],[2,2,2])]:
            def per_stop(v):return v.reshape(5,N,-1)[order].transpose(0,1)
            y=a['paths'][:,START+399]-a['poses'][poses]
            groups.append(dict(base=prior[poses].expand(N,-1,-1),valid=valid[poses].expand(N,-1,-1),
                radio=per_stop(adj),feat=per_stop(f),tx=expanded[order].expand(N,-1,-1),
                times=torch.tensor((START+399)/100.,dtype=torch.float32).expand(N,-1),
                target=torch.tensor(y,dtype=torch.float32),ok=torch.tensor(ok).expand(N,-1)))
    data={k:torch.cat([g[k] for g in groups]) for k in groups[0]}
    assert all(torch.isfinite(v).all() for v in data.values())
    for k,v in data.items():
        if k!='ok':assert torch.equal(v.reshape(-1,2,N,*v.shape[1:])[:,0,:,-1],v.reshape(-1,2,N,*v.shape[1:])[:,1,:,-1])
    if not smoke:torch.save(data,cache)
    return data

def augment(data,rng):
    flip=[k for k in (0,1) if rng.random()<.5]
    transpose=rng.random()<.5
    for k in ('base','valid','radio'):
        x=data[k].reshape(-1,3,24,24)
        for axis in flip:x=x.flip(-1-axis)
        if transpose:x=x.transpose(2,3)
        data[k]=x.flatten(2)
    for k in ('tx','target'):
        x=data[k]
        for axis in flip:x[:,:,axis]*=-1
        if transpose:x=x.flip(-1)
        data[k]=x

def objective(net,z):
    y=z['target']
    logits,move=net(*(z[k] for k in KEYS))
    grid=net.grid.reshape(-1,2)
    dist=(grid-y[:,:,None]).square().sum(-1)
    labs=(-dist/.7).softmax(-1)
    loss=-(labs*logits.log_softmax(-1)).sum(-1)
    p=logits.softmax(-1)
    # Additional supervision on observed displacement between consecutive endpoints.
    movement=(y-z['tx']).diff(dim=1)
    motion=F.smooth_l1_loss(move[:,1:],movement)
    hit=(p*(dist<4)).sum(-1)
    costs=loss-.35*hit
    return .6*costs[:,-1].mean()+.4*costs.mean()+.08*motion,costs[:,-1].mean()

def train():
    assert not (OUT/'models.pt').exists() and not (OUT/'test.json').exists()
    tic=time.time()
    parts=[features('train',i) for i in (0,1)]
    data={k:torch.cat([x[k] for x in parts]).cuda() for k in parts[0]}
    valid={k:v.cuda() for k,v in features('val').items()}
    print('Features ready',time.time()-tic,flush=True)
    saved=[];steps=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        net=MobileSearch().cuda()
        net.mu.copy_(data['feat'].mean((0,1)));net.sd.copy_(data['feat'].std((0,1)).clamp_min(1.e-4))
        opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.02)
        best=np.inf
        for step in range(1,451):
            j=torch.randint(len(data['tx']),(32,),device='cuda')
            sub={k:v[j] for k,v in data.items()}
            augment(sub,rng)
            loss,_=objective(net,sub)
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            if step%50==0:
                with torch.no_grad():
                    _,score=objective(net,valid)
                    if score.item()<best:
                        best=score.item();which=step
                        state={k:v.cpu().clone() for k,v in net.state_dict().items()}
        print(seed,which,best,flush=True)
        saved.append(state);steps.append(which)
    torch.save(dict(models=saved,steps=steps),OUT/'models.pt')
    print('Training and feature seconds',round(time.time()-tic,1))
if __name__=='__main__':
    torch.set_num_threads(3)
    train()
