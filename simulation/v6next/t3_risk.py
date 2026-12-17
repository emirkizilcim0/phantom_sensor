"""Separate first-choice model supervised by the impact of both small and large errors."""
import torch
import numpy as np
from torch.nn import functional as F
from t3_search import OUT,save,budget,logit,data,Search,SEEDS

def train(seed,dat,clock):
    m,y,vm,vy=dat
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=Search().cuda()
    opt=torch.optim.AdamW(net.net.parameters(),lr=.002,weight_decay=.001)
    path=OUT/f'risk_{seed}.pt'
    assert not path.exists()
    best=-1e10
    log=[]
    for step in range(1,1501):
        i=torch.cat([torch.randint(len(m)-25,(36,),device='cuda'),torch.randint(len(m)-25,len(m),(4,),device='cuda')])
        mm,yy=m[i],y[i]
        for k in range(2):
            if rng.random()<.5:
                mm=mm.flip([-1-k]);yy[:,:,k].neg_()
        if rng.random()<.5:mm=mm.transpose(2,3);yy=yy.flip(-1)
        d=torch.cdist(yy.nan_to_num(),net.xy.expand(len(mm),-1,-1))
        v=yy[:,:,0].isfinite()[:,:,None]
        target=(v*(.5*(d<2.)+.4*(d<=5.)+.1*torch.exp(-d/3))).sum(1)/v.sum(1)
        loss=F.binary_cross_entropy_with_logits(net(mm),target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step==1000:opt.param_groups[0]['lr']=.0004
        if step%100==0:
            clock.check(20)
            with torch.no_grad():
                p=net.xy[logit([net],vm).argmax(1)]
                err=(p[:,None]-vy).norm(dim=-1)
                good=vy[:,:,0].isfinite()
                groups=[good&(vy[:,:,1]>0),good&(vy[:,:,1]<=0)]
                a,b=torch.stack([torch.stack([(err[g]<2).float().mean(),(err[g]>5).float().mean()]) for g in groups]).mean(0).tolist()
                score=.5*a-.4*b
                log.append([step,a,b])
                if score>best:
                    best=score
                    torch.save(dict(state=net.net.state_dict(),step=step,val=[a,b]),path)
    print(seed,best,flush=True)
    save(OUT/f'risk_{seed}.json',log)

def load_risk():
    nets=[]
    for seed in SEEDS:
        net=Search()
        net.net.load_state_dict(torch.load(OUT/f'risk_{seed}.pt',map_location='cpu',weights_only=True)['state'])
        nets.append(net.eval())
    return nets

if __name__=='__main__':
    with budget().Budget('T3 large-error model',70) as c:
        c.watchdog()
        torch.set_float32_matmul_precision('high')
        dat=data()
        for seed in SEEDS:train(seed,dat,c)
