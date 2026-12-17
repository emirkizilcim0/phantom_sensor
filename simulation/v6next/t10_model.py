"""Transfer 10. Learned standability, long-error risk, and a scan-conditioned trust gate."""
import time,sys,json
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
import t9_fusion as f
import t9_search as s
from t10_data import OUT,OLD,BASE,d
from t9_data import w

SEEDS=(38,72,91)
def switch(old=False):
    s.BASE=f.BASE=BASE.parent/'transfer_09' if old else BASE
    s.OUT=f.OUT=OLD if old else OUT

def maps(part,old=False):
    switch(old)
    return s.dataset([part],'cpu')

def setup():
    switch(True)
    return s.load('cpu'),f.load('near',450,'cpu')

class Standing(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('xy',s.G.T.reshape(1,2,24,24)/6.)
        self.stem=nn.Sequential(nn.PixelUnshuffle(4),nn.Conv2d(32,16,1),nn.SiLU())
        self.pred=nn.Sequential(s.block(18,24),s.block(24,24),s.block(24,24,2),
                   s.block(24,24,3),s.block(24,16),nn.Conv2d(16,1,1))

    def forward(self,m):
        return self.pred(torch.cat((self.stem(m),self.xy.expand(len(m),-1,-1,-1)),1)).flatten(1)

def fit_stand():
    start=time.time()
    parts=[maps('map'),maps('map',True),maps('train',True)]
    m,points,label=[torch.cat([p[i] for p in parts]).cuda() for i in (0,2,3)]
    # Fit a translation-invariant risk layer from training offsets. Each coefficient
    # estimates the average excess error cost of selecting a displaced cell.
    g=s.G.cuda()
    y=points.reshape(-1,2)
    ix=(y/.6+11.5).round().long()
    residual=y-g[ix[:,1]*24+ix[:,0]]
    offsets=(g[:,None]-g).reshape(-1,2)
    delta=((offsets/.6).round().long()+23)
    bins=torch.cartesian_prod(torch.arange(-23,24),torch.arange(-23,24)).cuda()*.6
    # Smooth long-error penalty. Saturate beyond ten metres.
    risk=torch.cat([((torch.cdist(q,residual[:8192])-4.)/6.).clamp(0,1).mean(1) for q in bins.split(128)])
    torch.save(risk[delta[:,0]*47+delta[:,1]].reshape(len(g),-1).cpu(),OUT/'tail.pt')
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        model=Standing().cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.005)
        for step in range(750):
            j=torch.randint(len(m),(32,),device='cuda')
            a,b=m[j],label[j].reshape(-1,24,24)
            if step==600:opt.param_groups[0]['lr']=.0004
            for dim in (-1,-2):
                if rng.random()<.5:a,b=a.flip(dim),b.flip(dim)
            if rng.random()<.5:a,b=a.transpose(-1,-2),b.transpose(-1,-2)
            loss=F.binary_cross_entropy_with_logits(model(a),b.flatten(1))
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        print('standing',seed,loss.detach().item(),flush=True)
        torch.save(model.cpu().state_dict(),OUT/f'stand{seed}.pt')
    print('standing time',time.time()-start)

class Trust(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.register_buffer('mean',torch.zeros(n))
        self.register_buffer('std',torch.ones(n))
        self.net=nn.Sequential(nn.Linear(n,12),nn.SiLU(),nn.Dropout(.2),nn.Linear(12,1))
    def forward(self,x):
        return self.net(((x-self.mean)/self.std).clamp(-4,4)).sigmoid()

def load(kind):
    return torch.load(OUT/(kind+'.pt'),weights_only=True,map_location='cpu')

def ensemble(kind):
    nets=[]
    for seed in SEEDS:
        state=load(kind+str(seed))
        net=Standing() if kind=='stand' else Trust(len(state['mean']))
        net.load_state_dict(state)
        nets.append(net.eval())
    return nets

@torch.no_grad()
def evidence(nets,x,tx,prior):
    # All radio features come from the frozen networks, including disagreement.
    logits=[];ls=[]
    for model in nets:
        a,b=model(x,tx,s.G.expand(len(x),-1,-1))
        logits.append(a-a.mean(1,keepdim=True));ls.append(b)
    logits=torch.stack(logits)
    near=torch.stack(ls)
    u=logits.mean(0)
    p=prior.softmax(1)
    q=(prior+u).softmax(1)
    features=torch.stack([near.mean(0),near.std(0),logits.std(0).mean(1),
                   u.std(1),u.max(1).values,u.min(1).values,(p*u).sum(1),(q*u).sum(1),
                   (p-q).abs().sum(1),p.max(1).values,q.max(1).values,tx.norm(dim=1)],1)
    return u,features

@torch.no_grad()
def features(part,draw=0):
    prop,rf=setup()
    m,y,_,ok,tx=maps(part)
    clean,empty,t,Y=f.radio(part,'cpu')
    assert torch.equal(tx.flatten(0,1),t)
    assert torch.equal(y.repeat_interleave(2,0),Y)
    base,stand=s.encode(prop,m)
    ext=torch.stack([net(m.flip(dims)).view(-1,24,24).flip(dims).flatten(1)
               for net in ensemble('stand') for dims in ((),(-1,),(-2,),(-1,-2))]).mean(0).sigmoid()
    prior=base.repeat_interleave(20,0)
    X=f.observed(clean,empty,torch.Generator().manual_seed(957+draw)).flatten(0,1)
    TX=t.repeat_interleave(10,0)
    delta,feat=zip(*(evidence(rf,a,b,c) for a,b,c in zip(X.split(64),TX.split(64),prior.split(64))))
    return dict(base=prior,old=stand.repeat_interleave(20,0),new=ext.repeat_interleave(20,0),
            ok=ok.repeat_interleave(20,0),tx=TX,y=Y.flatten(0,1),feat=torch.cat(feat),delta=torch.cat(delta),
            zero=((clean==empty[:,:,None,:]).all(-1).all(-1)).flatten())

def fit_gate():
    start=time.time()
    sets=[features('train',i) for i in range(3)]
    x,p,u,y=[torch.cat([r[key] for r in sets]) for key in ('feat','base','delta','y')]
    dist=torch.cdist(y,s.G)
    label=dist.argmin(1)
    a=p.softmax(1);b=(p+u).softmax(1)
    benefit=((a-b)*dist).sum(1)
    for seed in SEEDS:
        torch.manual_seed(seed)
        net=Trust(x.shape[1])
        net.mean.copy_(x.mean(0));net.std.copy_(x.std(0).clamp_min(1e-5))
        opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.05)
        for _ in range(500):
            j=torch.randint(len(x),(96,))
            gate=net(x[j])
            posterior=p[j]+gate*u[j]
            loss=F.cross_entropy(posterior,label[j])+.35*F.binary_cross_entropy(
                     gate.flatten(),torch.sigmoid(4*benefit[j]))
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        torch.save(net.state_dict(),OUT/f'gate{seed}.pt')
        print('gate',seed,loss.detach().item())
    print('gate time',time.time()-start)

@torch.no_grad()
def predict(prop,risk,data,gate,clearance,penalty,which='gate',shift=0):
    def donor(t):return t.view(-1,10,t.size(1)).roll(shift,1).flatten(0,1) if shift else t
    a=donor(data['delta'])
    trust=torch.stack([n(donor(data['feat'])) for n in gate]).mean(0)
    if which=='t9':return s.decode(prop,data['base']+a,data['old'],.2),trust
    if which=='scan':a=torch.zeros_like(a)
    elif which=='gate':a=trust*a
    logits=data['base']+a
    p=logits.softmax(1)
    valid=(data['old']+data['new'])/2
    bias=clearance*valid.clamp_min(.001).log()
    expected=p@risk.T
    chosen=torch.zeros_like(p)
    keep=torch.ones_like(p)
    out=[]
    for step in range(3):
        val=torch.stack([q.conditional(p*keep) for q in prop]).mean(0)
        score=val.clamp_min(1e-9).log()+bias
        if step==0:score=score-penalty*expected
        ix=score.masked_fill(chosen.bool(),-torch.inf).argmax(1,keepdim=True)
        out.append(ix);chosen.scatter_(1,ix,1.)
        mark=torch.zeros_like(p).scatter_(1,ix,1.)
        keep=keep*(1.-torch.stack([q.conditional(mark) for q in prop]).mean(0))
    return torch.cat(out,1),trust

if __name__=='__main__':
    torch.set_num_threads(3)
    if sys.argv[1]=='stand':fit_stand()
    elif sys.argv[1]=='gate':fit_gate()
