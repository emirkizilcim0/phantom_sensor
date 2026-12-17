"""Transfer 03. Learned marginal coverage decoder. Only poses, LiDAR and optional learned radio logits at inference."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import t2_lib as TL
from t3_trace import budget
from t3_audit import OUT,OLD,read,save

SEEDS=(325,832)
G=24

def cells(device):
    a=(torch.arange(G,device=device)-11.5)*.6
    return torch.cartesian_prod(a,a).flip(1)

def center(m,x):
    n=int(round(x/.15))
    b=np.roll(m[:2],-n,axis=-1)
    if n>0:b[...,-n:]=0
    if n<0:b[...,:-n]=0
    return b,np.array([n*.15,0],np.float32)

def examples(part):
    views=[];ys=[]
    meta=read(OLD/'manifest.json')['rooms']
    for name,t in read(OUT/'audit_02.json').items():
        if t['part']!=part:continue
        r=meta[name]
        m=np.load(TL.T2.CACHE/f'maps_{name}.npz')['DIV5'][-1]
        view,d=center(m,r['stops']['c'][0]-2.)
        y=np.full((32,2),np.nan,np.float32)
        y[:len(t['keep'])]=np.asarray(r['positions'])[t['keep']]-TL.SHIFT-d
        views.append(view);ys.append(y)
    return np.stack(views),np.stack(ys)

def layer(a,b,k=3,d=1):
    return nn.Sequential(nn.Conv2d(a,b,k,padding=k//2*d,dilation=d,bias=False),nn.GroupNorm(4,b),nn.SiLU())

class Search(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('xy',cells('cpu'))
        self.net=nn.Sequential(layer(4,32), layer(32,32),layer(32,32,d=2),layer(32,32,d=3),
                               layer(32,32,d=2),layer(32,16),nn.Conv2d(16,1,1))
        # Response to previous picks is learned from the residual target distribution.
        self.feedback=nn.Sequential(layer(1,8,5),layer(8,8,5),nn.Conv2d(8,1,5,padding=2))
    def forward(self,m):
        grid=self.xy.T.reshape(1,2,G,G).expand(len(m),-1,-1,-1)/7.
        u=F.avg_pool2d(m,4)
        return self.net(torch.cat((u,grid),1)).flatten(1)
    def adjust(self,history):
        return self.feedback(history.reshape(-1,1,G,G)).flatten(1)

def sequence(nets,logits):
    # logits includes the optional learned RF correction. Shared picks across the ensemble.
    chosen=torch.zeros_like(logits)
    idx=[]
    for i in range(3):
        v=logits if i==0 else logits+torch.stack([n.adjust(chosen) for n in nets]).mean(0)
        pick=v.masked_fill(chosen.bool(),-torch.inf).argmax(-1,keepdim=True)
        chosen=chosen.scatter(1,pick,1.)
        idx.append(pick)
    return nets[0].xy[torch.cat(idx,1)]

def logit(nets,m):
    out=[]
    for net in nets:
        for dims in [(),(-1,),(-2,),(-1,-2)]:
            out.append(net(m.flip(dims)).view(-1,G,G).flip(dims).flatten(1))
    return torch.stack(out).mean(0)

def objective(net,m,y):
    # Metric supervision from actual training coordinates, no target data used at prediction time.
    keep=y[:,:,0].isfinite()
    den=keep.sum(1,keepdim=True).float()
    dist=torch.cdist(y.nan_to_num(),net.xy.expand(len(m),-1,-1))
    hit=(dist<2.).float()
    mass=.83*hit+.17*torch.exp(-.25*dist.square())
    base=net(m)
    chosen=torch.zeros_like(base)
    loss=0.
    for k in range(3):
        out=base if k==0 else base+net.adjust(chosen)
        target=torch.bmm(keep[:,None].float(),mass).squeeze(1)/den
        loss=loss+F.binary_cross_entropy_with_logits(out,target)
        j=out.detach().masked_fill(chosen.bool(),-torch.inf).argmax(1,keepdim=True)
        chosen=chosen.scatter(1,j,1.)
        keep=keep & (hit.gather(2,j[:,None].expand(-1,32,1)).squeeze(-1)==0)
    return loss

def data():
    z=np.load(OUT/'scenes.npz')
    vm,vy=examples('val')
    tm,ty=examples('train')
    return [torch.as_tensor(a,dtype=torch.float32,device='cuda') for a in
            [np.concatenate([z['maps'],tm]),np.concatenate([z['labels'],ty]),vm,vy]]

def validation(pred,truth):
    d=(pred[:,None]-truth[:,:,None]).norm(dim=-1)
    valid=truth[...,0].isfinite()
    groups=[valid&(truth[...,1]>0),valid&(truth[...,1]<=0)]
    v=torch.stack([torch.stack([(d[...,0][g]<2).float().mean(),(d.min(-1).values[g]<2).float().mean()]) for g in groups]).mean(0)
    return v.tolist()

def fit(seed,data,clock):
    name=OUT/f'search_{seed}.pt'
    assert not name.exists()
    m,y,vm,vy=data
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=Search().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
    best=-1.
    log=[]
    for step in range(1,1501):
        i=torch.cat([torch.randint(len(m)-25,(36,),device='cuda'),torch.randint(len(m)-25,len(m),(4,),device='cuda')])
        mm,yy=m[i],y[i]
        for k in range(2):
            if rng.random()<.5:
                mm=mm.flip([-1-k]);yy[:,:,k].neg_()
        if rng.random()<.5:mm=mm.transpose(2,3);yy=yy.flip(-1)
        opt.zero_grad(set_to_none=True)
        loss=objective(net,mm,yy)
        loss.backward()
        opt.step()
        if step==1000:opt.param_groups[0]['lr']=.0004
        if step%100==0:
            clock.check(20)
            with torch.no_grad():
                p=sequence([net],logit([net],vm))
                a,b=validation(p,vy)
                log.append([step,a,b])
                print(seed,step,round(a,3),round(b,3),flush=True)
                val=b+.25*a
                if val>best:
                    best=val
                    torch.save(dict(state=net.state_dict(),step=step,val=[a,b]),name)
    save(OUT/f'search_{seed}.json',log)

def load_maps(device='cuda'):
    nets=[]
    for seed in SEEDS:
        n=Search()
        n.load_state_dict(torch.load(OUT/f'search_{seed}.pt',weights_only=True,map_location='cpu')['state'])
        nets.append(n.eval().to(device))
    return nets

if __name__=='__main__':
    with budget().Budget('T3 search training',110) as b:
        b.watchdog()
        torch.set_float32_matmul_precision('high')
        dat=data()
        for s in SEEDS:fit(s,dat,b)
