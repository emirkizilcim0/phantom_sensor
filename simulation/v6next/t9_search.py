"""Learn an endpoint distribution, standing feasibility and conditional 2 m region coverage."""
import sys, time, zlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from t9_data import w, OUT, BASE
from models.walk_search import XY,scan_map

GRID=24
G=torch.tensor(XY.copy())
SEEDS=(109,709,2203)
def scan(r,name):
    rng=np.random.default_rng(zlib.crc32(f'scan|{name}'.encode()))
    d=w.lc.to_rplidar(r)[1]
    return scan_map(np.where(d>0,d+rng.normal(0,10,len(d)),0),0)

def layout(row):
    with np.load(BASE/(row['name']+'.npz')) as z:
        assert row['digest']==str(z['digest']) and row['window_hash']==str(z['window_hash'])
        y=z['paths'][:,-1]-z['s']
        m=scan(z['ranges'],row['name'])
        ji=np.floor((XY+z['s']-z['origin'])/z['res']).astype(int)
        j,i=ji.T
        h,l=z['floor'].shape
        ok=(i>=0)&(i<h)&(j>=0)&(j<l)
        stand=np.zeros(len(XY),bool)
        stand[ok]=z['clear'][i[ok],j[ok]]>.30
        return m,y,z['samples'],stand,z['tx']-z['s']

def dataset(parts,dev):
    rows=sum([w.read(OUT/(part+'.json')) for part in parts],[])
    return [torch.tensor(np.stack(a),dtype=torch.float32,device=dev) for a in zip(*map(layout,rows))]

def block(i,o,d=1):
    return nn.Sequential(nn.Conv2d(i,o,3,padding=d,dilation=d,bias=False),nn.GroupNorm(4,o),nn.SiLU())

class Proposals(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('grid',G.T.reshape(1,2,24,24)/6.)
        self.cnn=nn.Sequential(block(4,24),block(24,24),block(24,24,2),block(24,24,3),
                               block(24,24,2),block(24,16),nn.Conv2d(16,2,1))
        # Point-to-region coverage, learned from true training offsets.
        self.cover=nn.Conv2d(1,1,9,padding=4,bias=False)
    def forward(self,m):
        x=F.avg_pool2d(m,4)
        return self.cnn(torch.cat((x,self.grid.expand(len(m),-1,-1,-1)),1)).flatten(2)
    def conditional(self,p):
        return self.cover(p.view(-1,1,24,24)).flatten(1)

def fit(seed,data):
    m,y,points,stand,_=data
    dev=m.device
    torch.manual_seed(seed)
    net=Proposals().to(dev)
    g=G.to(dev)
    # Empirical probabilities across independent walks and additional valid locations.
    targets=[]
    with torch.no_grad():
        for pts in (points,y):
            d=torch.cdist(pts,g.expand(len(m),-1,-1))
            freq=m.new_zeros((len(m),len(g)))
            freq.scatter_add_(1,d.argmin(2),torch.ones_like(d[:,:,0]))
            targets.append(freq/pts.shape[1])
        mix=.76*targets[0]+.24*targets[1]
        # Average coverage label by pixel displacement across subcell offsets.
        q=points.flatten(0,1)
        idx=((q/.6+11.5).round().long()).clamp(0,23)
        residual=q-g[idx[:,1]*24+idx[:,0]]
        offsets=torch.cartesian_prod(torch.arange(-4,5,device=dev),torch.arange(-4,5,device=dev)).flip(1)*.6
        labels=(torch.cdist(residual,offsets)<2.).float().mean(0).reshape(1,1,9,9)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.004)
    for step in range(950):
        if step==750:optimizer.param_groups[0]['lr']=.0006
        j=torch.randint(len(m),(32,),device=dev)
        img=m[j]
        target=torch.stack([mix[j],stand[j]],1).view(-1,2,24,24)
        for dim in (-1,-2):
            if np.random.default_rng(seed+step+dim*10000+30000).random()<.5:
                img=img.flip(dim);target=target.flip(dim)
        if step%2:
            img=img.transpose(2,3);target=target.transpose(2,3)
        out=net(img)
        density,ok=target.flatten(2).unbind(1)
        loss=F.cross_entropy(out[:,0],density)+.65*F.binary_cross_entropy_with_logits(out[:,1],ok)
        loss=loss+F.mse_loss(net.cover.weight,labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    net.cover.weight.data.clamp_(0,1)
    torch.save(net.state_dict(),OUT/f'proposal_{seed}.pt')
    print('proposal',seed,round(float(loss.detach()),3),flush=True)
    return net.eval()

@torch.no_grad()
def encode(nets,m):
    pred=[]
    for net in nets:
        for dims in ((),(-1,),(-2,),(-1,-2)):
            p=net(m.flip(dims)).view(len(m),2,24,24).flip(dims).flatten(2)
            pred.append(p)
    logits=torch.stack(pred).mean(0)
    return logits[:,0].log_softmax(1), logits[:,1].sigmoid()

@torch.no_grad()
def decode(nets,logits,stand,weight):
    # The same fitted kernel maps endpoint scores to coverage and previous picks
    # to probabilities already covered. A fixed three slots, with no larger radius.
    keep=torch.ones_like(logits)
    p=logits.softmax(1)
    marks=torch.zeros_like(p)
    picks=[]
    for _ in range(3):
        hit=torch.stack([n.conditional(p*keep) for n in nets]).mean(0)
        z=hit.clamp_min(1e-10).log()+weight*stand.clamp_min(1.e-5).log()
        ix=z.masked_fill(marks.bool(),-torch.inf).argmax(1,keepdim=True)
        marks.scatter_(1,ix,1.)
        picks.append(ix)
        one=torch.zeros_like(p).scatter_(1,ix,1.)
        keep=keep*(1.-torch.stack([n.conditional(one) for n in nets]).mean(0))
    return torch.cat(picks,1)

def load(dev):
    nets=[]
    for s in SEEDS:
        n=Proposals()
        n.load_state_dict(torch.load(OUT/f'proposal_{s}.pt',weights_only=True,map_location='cpu'))
        nets.append(n.eval().to(dev))
    return nets

def old(m):
    from t4_floor import Screen
    sc=Screen()
    p,_=sc.candidates(*sc.encode(m.cpu()),.45)
    return torch.cdist(p,G[None]).argmin(-1)

def train():
    start=time.time()
    data=dataset(['train','map'],'cuda')
    nets=[fit(s,data) for s in SEEDS]
    torch.cuda.synchronize()
    print('elapsed',round(time.time()-start,2),flush=True)
    m,y,_,stand,_=dataset(['val'],'cpu')
    nets=[n.cpu() for n in nets]
    p,ok=encode(nets,m)
    for wt in ['T4',0.,.05,.1,.2,.4,.8]:
        ix=old(m) if wt=='T4' else decode(nets,p,ok,wt)
        hit=torch.cdist(y,G[ix])<2
        print(wt,'first any valid',*[round(float(x.float().mean()),3) for x in
              (hit[:,:,0],hit.any(-1),stand.gather(1,ix))],flush=True)

if __name__=='__main__':
    torch.set_num_threads(3)
    train()
