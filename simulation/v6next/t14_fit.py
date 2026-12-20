"""Train a three-stop spatial distribution, clearance and large-error predictors."""
import hashlib,json,sys,time
import numpy as np
import torch
from torch.nn import functional as F
import t12_eval as ev
from t12_train import OUT as PREV, BASE as CACHE, START, N, XY, w, ts, KEYS
from models.focus_search import FocusSearch

OUT=PREV.parent/'transfer_14'
BASE=CACHE.parent/'transfer_14'
INPUT=KEYS[:-1]
GRID=torch.tensor(XY)
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
def save(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,default=float,allow_nan=False))

@torch.no_grad()
def extract(part):
    audit=w.read(OUT/f'audit_{part}.json')
    assert audit['visible']==audit['intersections']==0
    rows=w.read(OUT/(part+'.json'))
    enc=ev.t.tr.Front().eval()
    groups=[]
    for row in rows:
        name=row['name']
        with np.load(BASE/f'{name}_trip.npz') as a,np.load(BASE/f'{name}_radio.npz') as x,np.load(BASE/f'{name}.npz') as z:
            scans=torch.tensor(np.stack([ev.t.tr.t.s.scan(v,name+str(k)) for k,v in enumerate(a['ranges'])]))
            tx=torch.tensor(a['tx']-a['poses'],dtype=torch.float32)
            rng=np.random.default_rng([row['seed'],0,121])
            clean=x['clean'][:3]
            scale=x['empty'][:3].mean(-1)[:,:,None,None]
            raw=np.abs(clean+.02*scale*rng.standard_normal(clean.shape,dtype=np.float32))
            assert raw.shape==(3,N,400,52) and np.isfinite(raw).all()
            prior,valid=enc.map_features(scans)
            prior=prior.repeat_interleave(N,0)
            fields=(prior,valid.repeat_interleave(N,0),*enc.radio_features(prior,torch.tensor(raw).flatten(0,1),tx.repeat_interleave(N,0)))
            def ordered(v):return v.reshape(3,N,-1).transpose(0,1)
            b,v,r,f=map(ordered,fields[:4])
            # Simulator geometry is used strictly as a training label / audit metric.
            y=a['paths'][:,START+399]-a['poses']
            ji=np.floor((XY+a['poses'][2]-z['origin'])/z['res']).astype(int)
            j,i=ji.T
            h,l=z['clear'].shape
            ok=(i>=0)&(i<h)&(j>=0)&(j<l)
            ok[ok]=z['clear'][i[ok],j[ok]]>.30
            groups.append(dict(base=b,valid=v,radio=r,feat=f,tx=tx.expand(N,-1,-1),
                 target=torch.tensor(y,dtype=torch.float32),ok=torch.tensor(ok).expand(N,-1),
                 times=torch.tensor((START+399)/100.,dtype=torch.float32).expand(N,-1)))
    result={k:torch.cat([g[k] for g in groups]) for k in groups[0]}
    assert all(torch.isfinite(v).all() for v in result.values())
    return result

def augment(z,rng):
    # Identical symmetry applied to all stops, displacement, floor labels and endpoints.
    flip=[k for k in (0,1) if rng.random()<.5]
    swap=rng.random()<.5
    for k in ('base','valid','radio','ok'):
        a=z[k].unflatten(-1,(24,24))
        for d in flip:a=a.flip(-1-d)
        if swap:a=a.transpose(-1,-2)
        z[k]=a.flatten(-2)
    for k in ('tx','target'):
        for d in flip:z[k][...,d]*=-1
        if swap:z[k]=z[k].flip(-1)

def loss(net,z):
    logits,clear,hit,tail,err=net(*(z[k] for k in INPUT))
    distance=(net.grid.reshape(-1,2)-z['target'][:,-1,None]).norm(dim=-1)
    truth=(-distance.square()/.6).softmax(-1)
    ce=-(truth*logits.log_softmax(-1)).sum(-1).mean()
    def bce(pred,labels):
        return F.binary_cross_entropy_with_logits(pred,labels.float(),reduction='none')
    weight=(.25+100*z['base'][:,-1].softmax(-1))
    aux=(bce(clear,z['ok'])+.8*bce(tail,distance>6)+2*bce(hit,distance<2)
        +F.smooth_l1_loss(err,distance/4,reduction='none'))
    return ce+(weight*aux).mean()

def forward(nets,z):
    return torch.stack([torch.stack(m(*(z[k] for k in INPUT))) for m in nets]).mean(0)

def fit(data,val,radio):
    states=[]
    for seed in (1401,1411,1421):
        rng=np.random.default_rng(seed)
        torch.manual_seed(seed)
        net=FocusSearch(radio).to(DEVICE)
        net.mu.copy_(data['feat'].mean((0,1)))
        net.sd.copy_(data['feat'].std((0,1)).clamp_min(.0001))
        best=float('inf')
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.03)
        for step in range(1,501):
            idx=torch.randint(len(data['tx']),(48,),device=DEVICE)
            z={k:v[idx] for k,v in data.items()}
            augment(z,rng)
            objective=loss(net,z)
            opt.zero_grad(set_to_none=True)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2)
            opt.step()
            if step%50==0:
                with torch.no_grad():
                    score=loss(net,val).item()
                    if score<best:
                        state={k:v.cpu().clone() for k,v in net.state_dict().items()}
                        best=score
                        which=step
        states.append(state)
        print('radio',radio,seed,which,best,flush=True)
    return states

def load(states,radio):
    nets=[]
    for state in states:
        net=FocusSearch(radio)
        net.load_state_dict(state)
        nets.append(net.eval())
    return nets

def hashes():
    from pathlib import Path
    files=[Path(__file__),Path(__file__).with_name('t14_eval.py'),Path(__file__).with_name('t14_data.py'),
           Path(__file__).parents[2]/'models/focus_search.py',ts.HOME/'encoder.pt',
           ts.HOME/'decode.pt',PREV/'models.pt',*[OUT/k for k in ['train.json','val.json','PLAN.md','focus.pt','choice.json']]]
    return {str(p.relative_to(OUT.parents[2])):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

@torch.no_grad()
def baseline(z):
    nets=ev.load()
    l=torch.stack([net(*(z[k] for k in KEYS))[0][:,-1] for net in nets]).mean(0)
    idx,p=ts.load_decoder()(l,z['valid'][:,-1])
    return idx,p

def decode(pred,z,config):
    mix,geom,risk=config
    logits,clear,hit,tail,dist=pred
    prior=z['base'][:,-1]
    p=(mix*logits+(1-mix)*prior).softmax(1)
    valid=(clear.sigmoid()+z['valid'][:,-1])/2
    dec=ts.load_decoder()
    keep=torch.ones_like(p)
    chosen=[]
    for j in range(3):
        scores=dec.cover(p*keep).clamp_min(1.e-8).log()+geom*valid.clamp_min(.001).log()
        if not j:
            scores+=.2*hit.clamp(-6,0)-risk*(tail.sigmoid()+.45*dist)
        else:
            scores.scatter_(1,torch.cat(chosen,1),-torch.inf)
        i=scores.argmax(1,keepdim=True)
        chosen.append(i)
        keep*=1-dec.cover(torch.zeros_like(p).scatter_(1,i,1.))
    return torch.cat(chosen,1),p

def measure(idx,z):
    d=(GRID[idx]-z['target'][:,-1,None]).norm(dim=-1).numpy()
    clear=z['ok'].gather(1,idx).numpy()
    return dict(median=np.median(d[:,0]),p90=np.percentile(d[:,0],90),
                within1=(d[:,0]<1).mean(),first=(d[:,0]<2).mean(),any3=(d.min(1)<2).mean(),
                over6=(d[:,0]>6).mean(),valid=clear.mean(),clear_hit=((d<2)&clear).any(1).mean()),d

@torch.no_grad()
def choose(models,val):
    cfg={}
    results={'T12':measure(baseline(val)[0],val)[0]}
    for name,states in models.items():
        pred=forward(load(states,name=='full'),val)
        trials=[]
        for mix in (.6,1.):
            for geom in (.3,.7,1.2):
                for risk in (0.,.5,1.,2.):
                    params=(mix,geom,risk)
                    idx,p=decode(pred,val,params)
                    a,d=measure(idx,val)
                    cost=(a['p90']+.5*a['median']+2*a['over6']-5*a['first']-4*a['any3']
                          -2*a['valid']-2*a['clear_hit'])
                    trials.append((cost,params,a))
        _,cfg[name],results[name]=min(trials,key=lambda item:item[0])
    save('choice.json',cfg)
    save('validation.json',results)
    print(cfg,results,flush=True)

def train():
    assert not (OUT/'lock.json').exists()
    old=ev.split(ev.t.features('train'),True)
    assert len(old['tx'])==192
    assert w.read(PREV/'audit_train.json')['visible']==0
    new=extract('train')
    val=extract('val')
    data={k:torch.cat([old[k],new[k]]).to(DEVICE) for k in new}
    v={k:t.to(DEVICE) for k,t in val.items()}
    print(len(data['tx']),'train walks',DEVICE,flush=True)
    models={name:fit(data,v,name=='full') for name in ('full','map')}
    torch.save(models,OUT/'focus.pt')
    choose(models,val)
    save('lock.json',hashes())

def smoke():
    z=ev.split(ev.t.features('train'),True)
    n=FocusSearch()
    objective=loss(n,z)
    objective.backward()
    assert torch.isfinite(objective)
    with torch.no_grad():
        a=FocusSearch(False)
        shuffled=dict(z,radio=z['radio'].roll(1,0),feat=z['feat'].roll(1,0))
        assert torch.equal(forward([a],z),forward([a],shuffled))
        pred=forward([n],z)
        idx,p=decode(pred,z,(1.,.5,1.))
        assert torch.all(idx.sort(1).values.diff(dim=1)>0)
        print('Passed',p.shape,measure(idx,z)[0])
        baseline(z)
        # The live encoder is traced at batch one. Compare to the batched research implementation.
        enc=torch.jit.load(str(ts.HOME/'encoder.pt'),map_location='cpu').eval()
        args=torch.rand(24,2,96,96),torch.rand(24,400,52),torch.rand(24,2)
        for batch,live in zip(ev.t.tr.Front().eval()(*args),enc(*(v[:1] for v in args))):
            torch.testing.assert_close(batch[:1],live,atol=2e-4,rtol=2e-4)
        print('Encoder parity passed')

if __name__=='__main__':
    torch.set_num_threads(3)
    if sys.argv[1]=='train':train()
    elif sys.argv[1]=='smoke':smoke()

