"""Independent distance head. Learn local hit and tail probabilities from OOF probability fields."""
from t27_fit import *
from torch import nn

class LocalRisk(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.register_buffer('mu',torch.zeros(n))
        self.register_buffer('sd',torch.ones(n))
        self.net=nn.Sequential(nn.Linear(n,24),nn.SiLU(),nn.Dropout(.15),nn.Linear(24,16),nn.SiLU(),nn.Linear(16,6))
    def forward(self,x):
        return self.net(((x-self.mu)/self.sd).clamp(-5,5))

def location_features(p,x):
    radius=(torch.arange(R)+.5)/2
    angle=(torch.arange(A)+.5)*2*torch.pi/A
    grid=(radius[:,None,None]*torch.stack([angle.cos(),angle.sin()],1)[None]).reshape(-1,2)
    # Spatial pooling over the already learned posterior, in the final stop frame.
    pp=torch.tensor(p,dtype=torch.float32).flatten(1)
    delta=torch.cdist(G,grid)
    fields=[pp@(delta<r).float().T for r in (1.,2.,3.,4.,5.,6.,7.,8.)]
    return torch.cat([torch.stack(fields,2),x[:,[7,12,13,31,32,34,35,37,38,39,40,41,42,43]].transpose(1,2)],2)

def set_data(part):
    x,ids,_,y,ok,hard=dev(part)
    if part=='train':
        packs=[np.load(OUT/f'oof_{i}.npz') for i in range(4)]
        indices=np.concatenate([a['index'] for a in packs])
        p=np.concatenate([a['posterior'] for a in packs])[indices.argsort()]
    else:
        assert part=='val'
        p=predict(x)
    v=location_features(p,x)
    d=(G-y[:,None]).norm(dim=2)
    labels=torch.stack([d<1,d<2,d<3,d>6,ok,d/4],2)
    return v,labels,ids,hard

def fit():
    assert not (OUT/'risk.pt').exists()
    v,y,ids,hard=set_data('train')
    a,b,q,_=set_data('val')
    def cost(o,z):
        clf=F.binary_cross_entropy_with_logits(o[...,:5],z[...,:5],reduction='none')
        return (clf*o.new_tensor([1,2,1,2,.5])).mean()+F.smooth_l1_loss(o[...,5],z[...,5])
    states=[]
    for seed in (2771,2781,2791):
        torch.manual_seed(seed)
        net=LocalRisk(v.shape[-1])
        net.mu.copy_(v.mean((0,1)));net.sd.copy_(v.std((0,1)).clamp_min(.005))
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.04)
        best=np.inf
        for k in range(1,501):
            i=torch.multinomial(1.+hard.float()*.4,48,replacement=True)
            j=torch.cat([ids[i],torch.randint(576,(len(i),9))],1)
            pred=net.train()(v[i[:,None],j])
            loss=cost(pred,y[i[:,None],j])
            opt.zero_grad();loss.backward();opt.step()
            if k%25==0:
                with torch.no_grad():
                    u=torch.arange(len(q))[:,None]
                    value=cost(net.eval()(a[u,q]),b[u,q]).item()
                if value<best:
                    best=value;epoch=k
                    state={k:v.clone() for k,v in net.state_dict().items()}
        states.append(state);print(seed,epoch,best,flush=True)
    torch.save(states,OUT/'risk.pt')

@torch.no_grad()
def local(v,ids):
    out=[]
    for state in torch.load(OUT/'risk.pt',map_location='cpu',weights_only=True):
        net=LocalRisk(v.shape[-1]);net.load_state_dict(state)
        o=net.eval()(v[torch.arange(len(v))[:,None],ids])
        out.append(torch.cat([o[:,:,:5].sigmoid(),o[:,:,5:]],2))
    return torch.stack(out).mean(0)

def rerank(ids,local_values,policy):
    protect,tail,h=policy
    near,hit,close,miss,valid,err=local_values.unbind(2)
    score=hit+.25*(near+close)-tail*miss+protect*valid-.25*err
    score[:,0]+=h
    order=torch.arange(3).expand_as(ids).clone()
    order.scatter_(1,score.argmax(1,keepdim=True),-1)
    return ids.gather(1,order.argsort(1))

def choose():
    assert not (OUT/'refine.json').exists()
    a,b,ids,hard=set_data('val')
    f,_,y,ok,fs,_=development('val')
    pred=infer(f)
    picked,old=choices(ids,pred,f[2],t.w.read(OUT/'choice.json')['policy'])
    def score(q):
        e=(G[q[:,0]]-y).norm(dim=1).numpy()
        return np.array([(e<2).mean(),(e<1).mean(),-(e>6).mean(),ok.gather(1,q[:,:1]).float().mean().item(),
                         -np.median(e),-np.percentile(e,90),-(e[hard]>6).mean()])
    base=score(ids)
    local_values=local(a,ids)
    trials=[]
    def add(q,policy):
        gain=score(q)-base
        if torch.equal(q,ids):return
        value=(gain+2*np.minimum(gain,0))@np.array([4,1,6,1,.3,.3,1])
        trials.append((bool((gain>=0).all()),value,policy,gain.tolist()))
    add(old,[])
    for protect in (0.,.4,1.):
        for tail in (.5,1.,2.):
            for h in (0.,.06,.15,.3,.5):
                cfg=[protect,tail,h]
                add(rerank(ids,local_values,cfg),cfg)
    eligible,value,cfg,gain=max(trials)
    target=labels(ids,y,ok,fs)[0].numpy()
    result=dict(eligible=eligible,center_policy=cfg,gain=gain,sector_hits=int((target==picked).sum()),
                larger_hits=int((target==f[0][:,:,3].argmax(1).numpy()).sum()),
                mass_hits=int((target==f[0][:,:,5].argmax(1).numpy()).sum()))
    save('refine.json',result);print(result)

if __name__=='__main__':
    torch.set_num_threads(2);fit();choose()
