"""Separate one-axis update, trained only after specifying SECONDARY.md."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transfer_plan import OUT
from transfer_train import load,prepare,predict,SEEDS,batches,save
from transfer_data import dataset
from transfer_trace import budget

FOLDER=OUT/'axis'


class Along(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal=nn.Sequential(nn.Conv2d(1,6,(7,1),stride=(2,1),padding=(3,0)),
                                   nn.GELU(),nn.Conv2d(6,8,(5,1),stride=(2,1),padding=(2,0)),nn.GELU())
        self.embed=nn.Sequential(nn.Linear(16,12),nn.SiLU(),nn.Linear(12,6))
        self.est=nn.Sequential(nn.Linear(18,12),nn.Tanh(),nn.Linear(12,1,bias=False))

    def forward(self,x):
        # Pool locally in time and share learned filters across groups of adjacent tones.
        z=x.flatten(0,1)
        z=z-z.mean(-1,keepdim=True)
        h=self.temporal(F.avg_pool2d(z[:,None],(5,2)))
        v=torch.cat([h.std(2),h.mean(2)],1).transpose(1,2)
        t=self.embed(v).mean(1).reshape(len(x),3,-1)
        return (self.est(t.flatten(1))-self.est(t.flip(1).flatten(1))).squeeze(1)


@torch.no_grad()
def context(ds,seed):
    model=load('context',seed)
    return predict(model,ds,prepare(ds))[0]


@torch.no_grad()
def inference(model,ds,base,key='x'):
    model.eval()
    xy=base.clone()
    xy[:,0]+=torch.cat([model(x.float()) for x in ds[key].split(128)])
    return xy


def fit(tr,va,seed,b):
    torch.manual_seed(seed)
    net=Along().cuda()
    pre,pre_v=context(tr,seed),context(va,seed)
    steps=1400
    opt=torch.optim.AdamW(net.parameters(),lr=.005,weight_decay=.01)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.005,total_steps=steps,pct_start=.1)
    idx,_=batches(tr,seed,steps,False)
    best,curve=float('inf'),[]
    for i,j in enumerate(idx.view(steps,12,2,2)[:,:,0].reshape(steps,24),1):
        if i%100==1:
            b.check(12)
        net.train()
        x=torch.where(torch.rand((len(j),1,1,1),device='cuda')<.5,tr['aug'][j],tr['x'][j]).float()
        correction=net(x)
        residual=correction+pre[j,0]-tr['target'][j,0]
        loss=F.smooth_l1_loss(residual,torch.zeros_like(residual))+.5*F.smooth_l1_loss(
            residual[::2],residual[1::2])+.03*correction.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        sch.step()
        if i in [100,300,600,900,1150,1400]:
            pred=inference(net,va,pre_v)
            val=float((pred[:,0]-va['target'][:,0]).abs().mean())
            curve.append(dict(step=i,mae=val))
            assert np.isfinite(val)
            if val<best:
                best=val
                torch.save(dict(weights=net.state_dict(),step=i,mae=val),FOLDER/f'axis_{seed}.pt')
    save(FOLDER/f'axis_{seed}.json',curve)
    print(seed,best,'context',float((pre_v[:,0]-va['target'][:,0]).abs().mean()),flush=True)


def main():
    assert (OUT/'SECONDARY.md').exists()
    FOLDER.mkdir(exist_ok=False)
    with budget().Budget('transfer axis diagnostic',180) as b:
        b.watchdog()
        tr,va=dataset('train',b),dataset('val',b)
        for seed in SEEDS:
            fit(tr,va,seed,b)
        del tr,va
        torch.cuda.empty_cache()
        for part in ['fresh','repeat']:
            d=dataset(part,b)
            values={k:[] for k in ['x','swap','off','base']}
            for seed in SEEDS:
                net=Along().cuda()
                net.load_state_dict(torch.load(FOLDER/f'axis_{seed}.pt',weights_only=True)['weights'])
                base=context(d,seed)
                values['base'].append(base.cpu().numpy())
                for k in ['x','swap','off']:
                    values[k].append(inference(net,d,base,k).cpu().numpy())
            np.savez_compressed(FOLDER/f'{part}.npz',rows=d['rows'],target=d['target'].cpu().numpy(),
                                **{k:np.mean(z,axis=0) for k,z in values.items()})
            del d


if __name__=='__main__':
    main()
