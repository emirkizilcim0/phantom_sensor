"""Exploratory motion reliability gate. Train and validate only."""
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import roc_auc_score
from t4_rank import OUT,read,save,score
from t3_audit import sidew

class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mu',torch.zeros(68))
        self.register_buffer('sd',torch.ones(68))
        self.stem=nn.Sequential(nn.Linear(68,24),nn.SiLU(),nn.Linear(24,8),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(16,12),nn.SiLU(),nn.Linear(12,1))
    def forward(self,x):
        z=self.stem(((x-self.mu)/self.sd).clamp(-8.,8.))
        return self.head(torch.cat((z.mean(1),z.max(1).values),1))[:,0]

def fit(seed,d,v):
    torch.manual_seed(seed)
    net=Gate()
    x=torch.tensor(d['natural'])
    y=torch.tensor(d['rows'][:,3]!=3).float()
    vx=torch.tensor(v['natural'])
    vy=torch.tensor(v['rows'][:,3]!=3).float()
    net.mu.copy_(x.mean((0,1)))
    net.sd.copy_(x.std((0,1)).clamp_min(.001))
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.01)
    active=(y==1).nonzero().flatten()
    still=(y==0).nonzero().flatten()
    best=1e9
    fp=OUT/f'gate_{seed}.pt'
    assert not fp.exists()
    for step in range(1,701):
        idx=torch.cat([j[torch.randint(len(j),(96,))] for j in (active,still)])
        loss=F.binary_cross_entropy_with_logits(net(x[idx]),y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step%50==0:
            with torch.no_grad():
                l=F.binary_cross_entropy_with_logits(net(vx),vy,reduction='none')
                cost=float(.5*(l[vy==1].mean()+l[vy==0].mean()))
                if cost<best:
                    best=cost
                    torch.save(dict(step=step,state=net.state_dict()),fp)
    net.load_state_dict(torch.load(fp,weights_only=True)['state'])
    return net(vx).sigmoid().detach().numpy()

def main():
    torch.set_num_threads(2)
    d=dict(np.load(OUT/'train.npz'));v=dict(np.load(OUT/'val.npz'))
    wt=np.mean([fit(seed,d,v) for seed in [253,528]],axis=0)
    rows=v['rows']
    st=rows[:,3]==3
    idx=rows[:,0].astype(int)
    hit=np.linalg.norm(v['proposals'][idx]-v['y'][:,None],axis=2)<2
    pr=v['prior'][idx]
    rf=score(v,'natural','cpu')*read(OUT/'rank_selection.json')['natural']['experimental']
    def rates(a):
        good=hit[np.arange(len(rows)),(pr+a*rf).argmax(1)]
        return [float(np.average(good[g],weights=sidew(v['y'][g]))) for g in (np.ones(len(st),bool),st,~st)]
    base=rates(0)
    full=rates(1)
    gate=rates(wt[:,None])
    report=dict(auc=float(roc_auc_score(~st,wt)),map=base,full=full,gate=gate,
                pass_screen=gate[0]>=full[0]+.01 and gate[0]>=base[0]+.025 and gate[1]>=full[1])
    save(OUT/'gate_validation.json',report)
    print(report)

if __name__=='__main__':main()
