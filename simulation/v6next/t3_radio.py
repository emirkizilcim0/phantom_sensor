"""Position-conditioned learned RF residual. Each training comparison is inside one room and motion stratum."""
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from t3_data import data
from t3_search import SEEDS,OUT,cells,save,budget,logit,load_maps,sequence

def features(x):
    # Per-stop generic sample statistics. No location or motion label enters.
    x=x.float().flatten(0,1)
    blocks=[]
    for k in (1,5,25,50):
        a=x.reshape(len(x),-1,k,52).mean(2)*(k**.5)
        s=a.square().mean(1).clamp_min(1e-6).sqrt()
        g=a/(s[:,None]+.0001)
        corr=g.transpose(1,2)@g/g.shape[1]
        off=corr.square().mean(1)
        blocks.extend([s.log(),off,corr.mean(1)])
    return torch.stack(blocks,1).view(-1,5,len(blocks),52)

class Contrast(nn.Module):
    def __init__(self):
        super().__init__()
        self.rf=nn.Sequential(nn.Conv1d(12,24,1),nn.SiLU(),nn.Conv1d(24,24,5,padding=2),nn.SiLU(),
                              nn.Conv1d(24,12,1),nn.AdaptiveAvgPool1d(1),nn.Flatten())
        self.head=nn.Sequential(nn.Linear(12,24),nn.SiLU(),nn.Linear(24,8,bias=False))
        self.link=nn.Sequential(nn.Linear(4,32),nn.SiLU(),nn.Linear(32,24),nn.SiLU(),nn.Linear(24,8))
        self.register_buffer('xy',cells('cpu'))
    def forward(self,x,st,tx,candidates=None):
        p=self.xy.expand(len(x),-1,-1) if candidates is None else candidates
        rf=self.rf(x.flatten(0,1)).view(len(x),5,-1)
        rf=self.head(rf)
        rf=rf-rf.mean(1,keepdim=True)
        loc=torch.cat([p[:,:,None]-st[:,None],(p[:,:,None]-tx[:,None,None]).expand(-1,-1,5,-1)],-1)
        d=self.link(loc/3.)
        return (rf[:,None]*d).sum((-1,-2))

def meta(b,rows):
    ri,q,u=torch.as_tensor(rows[:,:3],device='cuda').long().T
    z=b.center[ri]
    return b.stops[ri]-z[:,None],b.tx[ri]-z,b.pos[ri,q]-z,b.pos[ri,u]-z,ri

def pairs(rows):
    out=[]
    for i in np.unique(rows[:,0]):
        for m in range(4):
            j=np.flatnonzero((rows[:,0]==i)&(rows[:,3]==m))
            j=j[rows[j,1].argsort()]
            out.append(np.column_stack([j,np.roll(j,len(j)//2)]))
    p=np.vstack(out)
    assert (rows[p[:,0],1]!=rows[p[:,1],1]).all()
    return torch.as_tensor(p,device='cuda')

@torch.no_grad()
def correction(models,x,st,tx):
    blocks=[]
    for i in range(0,len(x),64):
        part=[]
        for n in models:
            for a,b in ((1,1),(1,-1),(-1,1),(-1,-1)):
                sign=st.new_tensor([a,b])
                d=n(x[i:i+64],st[i:i+64]*sign,tx[i:i+64]*sign).view(-1,24,24)
                dims=([-1] if a<0 else [])+([-2] if b<0 else [])
                part.append(d.flip(dims).flatten(1))
        blocks.append(torch.stack(part).mean(0))
    return torch.cat(blocks)

def fit(seed,train,val,clock):
    fp=OUT/f'radio_{seed}.pt'
    assert not fp.exists()
    torch.manual_seed(seed)
    b,rows,v=train
    st,tx,y,_,ri=meta(b,rows)
    x=v['x']
    # Grouped contrast on all pairings within each 10-example minibatch group.
    ix=[]
    for i in range(len(b.rooms)):
        for m in range(4):
            j=np.flatnonzero((rows[:,0]==i)&(rows[:,3]==m))
            ix.append(np.resize(j,512))
    ix=torch.as_tensor(np.stack(ix),device='cuda')
    vb,vr,vx=val
    vs,vt,vy,_,vi=meta(vb,vr)
    k,l=pairs(vr).T
    net=Contrast().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    best=1e9;hist=[]
    for step in range(1,1201):
        g=torch.randint(len(ix),(16,1),device='cuda')
        j=ix[g,torch.randint(512,(16,10),device='cuda')]
        h=j.flatten()
        sign=torch.randint(2,(16,1,2),device='cuda')*2.-1.
        s=sign.expand(-1,10,2).reshape(-1,2)
        candidates=(y[j]*sign)[:,None].expand(-1,10,-1,-1).reshape(-1,10,2)
        z=net(x[h],st[h]*s[:,None],tx[h]*s,candidates).reshape(16,10,10)
        z=z-z.mean(1,keepdim=True)
        loss=F.cross_entropy(z.flatten(0,1),torch.arange(10,device='cuda').repeat(16))+.005*z.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        if step%100==0:
            clock.check(15)
            with torch.no_grad():
                c=torch.stack([vy[k],vy[l]],1)
                f=net(vx['x'][k],vs[k],vt[k],c)-net(vx['x'][l],vs[k],vt[k],c)
                err=F.softplus(f[:,1]-f[:,0]).mean().item()
                acc=(f[:,0]>f[:,1]).float().mean().item()
                hist.append([step,err,acc])
                print(seed,step,round(err,5),round(acc,3),flush=True)
                if err<best:
                    torch.save(dict(state=net.state_dict(),step=step,val=[err,acc]),fp)
                    best=err
    save(OUT/f'radio_{seed}.json',hist)

def load_radio(device='cuda'):
    ns=[]
    for seed in SEEDS:
        n=Contrast()
        n.load_state_dict(torch.load(OUT/f'radio_{seed}.pt',map_location='cpu',weights_only=True)['state'])
        ns.append(n.eval().to(device))
    return ns

@torch.no_grad()
def calibrate(val):
    b,rows,v=val
    st,tx,y,_,ri=meta(b,rows)
    maps=load_maps()
    base=logit(maps,b.view)[ri]
    rf=correction(load_radio(),v['x'],st,tx)
    hits=(torch.cdist(y,cells('cuda'))<2.).float()
    metrics=[]
    for a in (0.,.125,.25,.5,1.,2.,4.):
        p=sequence(maps,base+a*rf)
        e=(p-y[:,None]).norm(dim=-1)
        metrics.append([a,F.binary_cross_entropy_with_logits(base+a*rf,hits).item(),(e[:,0]<2).float().mean().item(),(e.min(1).values<2).float().mean().item()])
    # Keep the nonzero research branch measurable even if the validated choice is to disable radio.
    save(OUT/'validation.json',dict(scores=metrics,choice=min(metrics,key=lambda x:x[1])[0],
                                   experimental=min(metrics[1:],key=lambda x:x[1])[0]))
    print(metrics)

if __name__=='__main__':
    with budget().Budget('T3 radio training',160) as c:
        c.watchdog()
        train=data('train',12,68420,features)
        val=data('val',8,69121,features)
        for seed in SEEDS:fit(seed,train,val,c)
        calibrate(val)
