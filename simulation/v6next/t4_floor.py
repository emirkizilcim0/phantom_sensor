"""Learn an extra map score from floor and standing-clearance supervision. No simulator geometry at inference."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from t4_rooms import OUT,PREV,AREAS,read,save
import t3_search as S

SEEDS=(317,589)
class Ground(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('xy',S.cells('cpu'))
        self.features=nn.Sequential(S.layer(4,24),S.layer(24,24),S.layer(24,24,d=2),S.layer(24,24,d=3),
                            S.layer(24,24,d=2),S.layer(24,16))
        self.pred=nn.Conv2d(16,3,1)
    def forward(self,x):
        xy=self.xy.T.reshape(1,2,24,24).expand(len(x),-1,-1,-1)/7
        return self.pred(self.features(torch.cat([F.avg_pool2d(x,4),xy],1))).flatten(2)

def fit(seed):
    torch.manual_seed(seed)
    net=Ground()
    a=np.load(PREV/'scenes.npz')
    masks=torch.tensor(np.load(OUT/'floors.npz')['labels'],dtype=torch.float32).flatten(2)
    m=torch.tensor(a['maps'],dtype=torch.float32)
    y=torch.tensor(a['labels'])
    targets=[]
    for t in y.split(64):
        d=(t[:,:,None]-net.xy).norm(dim=-1)
        targets.append((d<2.).float().sum(1)/t[:,:,0].isfinite().sum(1,keepdim=True))
    # Fraction of labels within 2 m with the proposed centre also suitable for standing.
    joint=torch.cat(targets)*masks[:,1]
    gt=torch.cat([masks,joint[:,None]],1).view(-1,3,24,24)
    rng=np.random.default_rng(seed)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.002)
    for step in range(1,1301):
        i=torch.randint(len(m),(36,))
        xx,yy=m[i],gt[i]
        for k in (-1,-2):
            if rng.random()<.5:xx=xx.flip(k);yy=yy.flip(k)
        if rng.random()<.5:xx=xx.transpose(2,3);yy=yy.transpose(2,3)
        loss=F.binary_cross_entropy_with_logits(net(xx),yy.flatten(2))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step==900:opt.param_groups[0]['lr']=.0004
        if step%250==0:print(seed,step,loss.item(),flush=True)
    with (OUT/f'ground_{seed}.pt').open('xb') as f:torch.save(net.state_dict(),f)

class Screen:
    def __init__(self):
        self.maps=S.load_maps('cpu')
        self.ground=[]
        for seed in SEEDS:
            n=Ground()
            n.load_state_dict(torch.load(OUT/f'ground_{seed}.pt',weights_only=True,map_location='cpu'))
            self.ground.append(n.eval())
    @torch.no_grad()
    def encode(self,images):
        base=S.logit(self.maps,images)
        joint=[]
        for n in self.ground:
            for dims in [(),(-1,),(-2,),(-1,-2)]:
                q=n(images.flip(dims)).view(-1,3,24,24).flip(dims).flatten(2)
                joint.append(q)
        return base,torch.stack(joint).mean(0)
    @torch.no_grad()
    def candidates(self,base,ground,weight):
        # Learned joint coverage score mixed with the historical learned score, by validation.
        z=torch.lerp(base,ground[:,2],weight)
        picks=S.sequence(self.maps,z)
        idx=(picks[:,:,None]-self.maps[0].xy).square().sum(-1).argmin(-1)
        return picks,z.gather(1,idx)

def truth(win,frame,xy):
    from familiar_plan import wall_clearance
    p=xy@np.stack([frame['u'],frame['v']])+np.asarray(frame['origin'])
    a,b=np.floor((p-win.origin)/win.res).astype(int).T
    h,w=win.floor.shape
    floor=(a>=0)&(a<w)&(b>=0)&(b<h)&win.floor[b.clip(0,h-1),a.clip(0,w-1)].astype(bool)
    return floor,np.array([wall_clearance(win,v) for v in p])

def choose():
    from t3_audit import gp,OLD
    import t2_plan as T
    vm,vy=S.examples('val')
    sc=Screen()
    b,h=sc.encode(torch.tensor(vm).float())
    rooms={**gp.load_rooms(),**read(OLD/'plan_new.json')}
    meta=read(OLD/'manifest.json')['rooms']
    cases=[]
    for k,r in read(PREV/'audit_02.json').items():
        if r['part']!='val':continue
        info=rooms[k]
        o,u,v=T.frame(info)
        dx=round((meta[k]['stops']['c'][0]-2.)/.15)*.15
        cases.append((gp.sim.load_window(info['area'],info['window']),dict(origin=o,u=u,v=v),dx))
    scores=[]
    for weight in (0.,.15,.3,.45,.6,.8,1.):
        p,z=sc.candidates(b,h,weight)
        a,c=S.validation(p,torch.tensor(vy))
        f,g=np.mean(np.stack([truth(win,r,q.numpy()+[2+dx,0]) for q,(win,r,dx) in zip(p,cases)]),(0,2))
        scores.append([weight,a,c,float(f),float(g)])
    allowed=[s for s in scores[1:] if s[2]>=scores[0][2]-.05] or scores[1:]
    best=max(allowed,key=lambda x:x[2]+.45*x[1]+.25*x[3]+.4*x[4])
    save(OUT/'floor_selection.json',dict(table=scores,weight=best[0]))
    print(scores,best)

if __name__=='__main__':
    torch.set_num_threads(3)
    for k in SEEDS:
        if not (OUT/f'ground_{k}.pt').exists():fit(k)
    choose()
