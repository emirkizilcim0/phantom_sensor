"""Train on 24 buildings, select the policy on 8, reserve 12 for a single evaluation."""
from t6_walk import ROOT,OUT,AREAS,read,save,sim,np,time
import sys
import torch
from models import walk_sensing as ws
from models.csi_presence_free import make_device,device_modulation,DEVICE_KINDS
from torch.nn import functional as F
torch.set_num_threads(2)
CACHE=OUT/'features'
CACHE.mkdir(exist_ok=True)
BUNDLE=OUT/'listen.pt'

def windows(amp):
    return np.stack([amp[:,i:i+400] for i in range(0,401,50)],1)
def features(amp):
    a=windows(amp)
    return ws.context(ws.describe(a.reshape(-1,400,52)).reshape(10,9,-1))

def prepare(meta,net):
    name=meta['name'];file=CACHE/(name+'.npz')
    if file.exists():return
    z=np.load(OUT/(name+'.npz'))
    a=np.load(OUT/'radio'/(name+'.npy'))
    raw=np.load(OUT/'replay'/(name+'.npz'))
    rec=raw['rec']
    k=rec[:,:,0].astype(int)
    truth=z['walk'][np.arange(10)[:,None],k]-z['robot']
    m=np.stack([ws.scan_map(d,0) for d in raw['scans'].reshape(-1,360)])
    heat,reg=ws.spatial(net,m)
    rng=np.random.default_rng(meta['seed']+401)
    devices=[]
    for n in range(2):
        mod=[]
        for j in range(10):
            q=make_device(rng,DEVICE_KINDS[(j+n+meta['seed'])%4])
            q['depth']=.1
            mod.append(device_modulation(q,800))
        devices.append(features(a*np.stack(mod)))
    np.savez_compressed(file,x=features(a),dev=np.stack(devices),base=rec,y=truth,
                        tx=z['tx']-z['robot'],heat=heat,reg=reg,images=m[::9],robot=z['robot'])
def data(part,wait=False):
    net=ws.load_search()
    buf=[]
    for meta in read(OUT/'rooms.json'):
        if meta['part']!=part:continue
        file=OUT/'replay'/(meta['name']+'.npz')
        if wait:
            start=time.time()
            while not file.exists() and time.time()-start<240:time.sleep(2)
            time.sleep(.08)
        prepare(meta,net)
        with np.load(CACHE/(meta['name']+'.npz')) as a:buf.append(dict(a))
    return {k:np.stack([q[k] for q in buf]) for k in buf[0]}

def train(x,y):
    x=torch.tensor(x.reshape(-1,x.shape[-1]),dtype=torch.float32)
    y=torch.tensor(y.reshape(-1),dtype=torch.float32)
    assert len(x)==len(y) and x.isfinite().all()
    states=[]
    for seed in [623,924,105]:
        torch.manual_seed(seed)
        n=ws.Heads(x.shape[1])
        n.mu.copy_(x.mean(0));n.sd.copy_(x.std(0).clamp_min(1e-5))
        opt=torch.optim.AdamW(n.parameters(),lr=.005,weight_decay=.04)
        for i in range(300):
            idx=torch.randint(len(x),(128,))
            loss=F.binary_cross_entropy_with_logits(n(x[idx]),y[idx],
                                                   pos_weight=(1-y.mean())/y.mean())
            opt.zero_grad();loss.backward();opt.step()
        states.append(n.state_dict())
    return states

def occupancy(d):
    return np.broadcast_to((np.arange(10)<7)[None,:,None],d['x'].shape[:-1])
def scores(d,w):
    return dict(wifi=ws.score(ws.load_heads(w['wifi']),d['x']),
                fusion=ws.score(ws.load_heads(w['fusion']),ws.fusion_features(d['x'],d['base'])))
def geometry(d,alpha):
    p,s=ws.proposals(d['reg'].reshape(-1,2,576),alpha)
    shape=d['y'].shape[:-1]
    return p.reshape(*shape,3,2),s.reshape(*shape,3)
def rank_input(d,p,s,x):
    return ws.ranking_features(x,p,d['tx'][:,None,None,:],s)
def err(p,d):
    return np.linalg.norm(p-d['y'][...,None,:],axis=-1)
def ranked(d,p,s,w,x):
    z=ws.score(ws.load_heads(w['rank']),rank_input(d,p,s,x))
    order=np.argsort(-z,axis=-1)
    return np.take_along_axis(p,order[...,None],axis=-2)
def shuffle(x,i):
    z=x.copy();z[:,:6]=np.roll(x[:,:6],i,axis=1)
    return z
def val_hit(d,p):
    return (err(p,d)[:,:6,:,0]<2).mean()
def choose(a,b):
    x=np.concatenate([a['x'],*a['dev'].transpose(1,0,2,3,4)])
    w={'wifi':train(x,np.tile(occupancy(a),(3,1,1))),
       'fusion':train(ws.fusion_features(a['x'],a['base']),occupancy(a))}
    pres=scores(b,w)
    raw=b['base'][...,5]>0
    summary={}
    for name,pred in pres.items():
        # Conservative validation operating point. No new empty alarms in this validation sample.
        threshold=max(.50,float(pred[:,7:].max())+.001)
        yes=pred>=threshold
        summary[name]=dict(threshold=threshold,alone=yes[:,:6].mean(),
                           combined=(raw|yes)[:,:6].mean(),end=(raw|yes)[:,:6,-1].mean())
    name=max(summary,key=lambda k:summary[k]['combined'])
    old=raw[:,:6].mean()
    w.update(head=name,threshold=summary[name]['threshold'],assist=bool(summary[name]['combined']>old))
    spatial=[]
    for alpha in (0.,.5,1.):
        p,s=geometry(b,alpha)
        e=err(p,b)[:,:6]
        spatial.append(dict(alpha=alpha,first=(e[...,0]<2).mean(),best=(e.min(-1)<2).mean(),
                            median=np.median(e[...,0])))
    alpha=max(spatial,key=lambda m:m['first']+.5*m['best'])['alpha']
    p,s=geometry(a,alpha)
    inp=rank_input(a,p,s,a['x'])[:,:6]
    w.update(rank=train(inp,err(p,a)[:,:6]<2),alpha=alpha)
    p,s=geometry(b,alpha)
    hits=val_hit(b,ranked(b,p,s,w,b['x']))
    ctrl=np.mean([val_hit(b,ranked(b,p,s,w,shuffle(b['x'],i))) for i in range(1,6)])
    prior=val_hit(b,p)
    w['rerank']=bool(hits>=max(ctrl,prior)+.05)
    decision=dict(classic=old,options=summary,spatial=spatial,rank=hits,map=prior,shuffle=ctrl,
                  **{k:w[k] for k in ['alpha','head','threshold','assist','rerank']})
    return w,decision

if __name__=='__main__':
    a=data('train',wait=True)
    print('Training features ready',flush=True)
    b=data('val',wait=True)
    w,decision=choose(a,b)
    print(decision,flush=True)
    save(OUT/'selection.json',decision)
    with BUNDLE.open('xb') as f:torch.save(w,f)
