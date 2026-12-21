from common import *
import torch,time
from torch import nn
import e15_lab
SEEDS=(431,937)
class B3(nn.Module):
    def __init__(self):
        super().__init__()
        net=e15_lab.build_net(fs=25,rep='dyn')
        self.csi,self.gru,self.pres=net.csi,net.gru,net.pres
    def forward(self,x):
        # B3c-dyn: time pooling then AM1. Express Sionna amplitudes in per-window units.
        B,T=x.shape[:2]
        a=x.reshape(B*T,100,4,52).mean(2)
        a=a/a.flatten(1).median(-1).values[:,None,None].clamp_min(1e-12)
        log=a.clamp_min(1e-3).log()
        d=log-log.mean(1,keepdim=True)
        scale=d.diff(dim=1).abs().flatten(1).median(-1).values[:,None,None]+1e-6
        e=self.csi((d/scale).clamp(-30,30).transpose(1,2)).reshape(B,T,64)
        # Constant zero context in place of position, time and map.
        h=self.gru(nn.functional.pad(e,(0,37)))[0][:,-1]
        return self.pres(h).flatten()
def layout(raw,k):
    return raw.reshape(-1,k,400,52)
@torch.no_grad()
def predict(raw,k,device):
    s=[]
    for seed in SEEDS:
        m=B3()
        m.load_state_dict(torch.load(OUT/f'b3_{k}_{seed}.pt',map_location='cpu',weights_only=True)['state'])
        m.to(device).eval()
        s.append(torch.cat([m(x.to(device)).sigmoid().cpu() for x in torch.from_numpy(layout(raw,k)).split(64)]).numpy())
    return np.mean(s,axis=0).reshape(raw.shape[:3] if k==1 else raw.shape[:2])
def fit(a,b,val,k,seed):
    torch.manual_seed(seed)
    net=B3().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.002,total_steps=1500)
    loss=nn.BCEWithLogitsLoss()
    vx=torch.from_numpy(layout(val,k)).cuda()
    vy=torch.tensor(labels(len(vx)//2),device='cuda',dtype=torch.float32)
    best=float('inf')
    t=time.time()
    for step in range(1,1501):
        net.train()
        ids=torch.randint(len(a),(32,),device='cuda')
        js=torch.randint(3,(32,1),device='cuda') if k==1 else torch.arange(3,device='cuda')[None]
        pos=a[ids[:,None],js]
        bg=b[ids[:,None],js][:,:,None,:]
        y=torch.randint(2,(32,),device='cuda')
        x=(torch.where(y[:,None,None,None].bool(),pos,bg)+.02*bg.mean(-1,keepdim=True)*torch.randn_like(pos)).abs()
        l=loss(net(x),y.float())
        opt.zero_grad(set_to_none=True)
        l.backward()
        opt.step()
        sched.step()
        if step%100==0:
            net.eval()
            with torch.no_grad():
                score=float(loss(torch.cat([net(batch) for batch in vx.split(64)]),vy))
            if score<best:
                best=score
                torch.save(dict(state=net.state_dict(),k=k,seed=seed,step=step,bce=score),OUT/f'b3_{k}_{seed}.pt')
            print(k,seed,step,round(score,5),round(time.time()-t,2),flush=True)
    assert np.isfinite(best)
if __name__=='__main__':
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'lock.json').exists()
    start=hashes()
    tr,va=get('train'),get('val')
    assert len(tr[0])==512 and len(va[0])==128
    val=draw(va,30117)
    scores,native=baselines(val)
    print('native',native,'GPU',torch.cuda.get_device_name(),flush=True)
    a,b=[torch.from_numpy(x).cuda() for x in tr]
    for k in [1,3]:
        for seed in SEEDS:
            fit(a,b,val,k,seed)
        scores['B3c-'+str(k*4)]=predict(val,k,'cuda')
    thresholds={h+'_'+n:cutoff(s) for h,n,s in modes(scores)}
    assert hashes()==start
    np.savez(OUT/'val_scores.npz',**scores)
    save(OUT/'lock.json',dict(inputs=start,native=native,thresholds=thresholds,weights={p.name:sha(p) for p in OUT.glob('b3_*.pt')}))
    print('locked',thresholds,flush=True)
