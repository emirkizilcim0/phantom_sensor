"""Candidate comparisons trained on held-out upstream predictions, never T25 in-sample logits."""
from t25_policy import *
from t25_fit import prev
from torch import nn
from torch.nn import functional as F

class Comparison(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('avg',torch.zeros(88))
        self.register_buffer('std',torch.ones(88))
        self.stem=nn.Sequential(nn.Linear(88,36),nn.SiLU(),nn.Dropout(.2),nn.Linear(36,18),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(54,24),nn.SiLU(),nn.Linear(24,6))
    def forward(self,u):
        h=self.stem(((u-self.avg)/self.std).clamp(-5,5))
        pool=torch.cat([h.mean(1,keepdim=True),h.amax(1,keepdim=True)],2)
        return self.head(torch.cat([h,pool.expand(-1,3,-1)],2))

def candidates(x,ids):
    local=F.avg_pool2d(x.unflatten(2,(24,24)),5,1,2).flatten(2)
    return torch.cat([x,local],1).transpose(1,2)[torch.arange(len(x))[:,None],ids]

def prepare(part):
    x,ids,_,y,ok,hard=dev(part)
    d,ang,hit,far=labels(y).unbind(1)
    tag=torch.stack([ang,hit,far,(d<1).float(),ok.float(),d/4],2)
    return candidates(x,ids),tag[torch.arange(len(x))[:,None],ids],hard
def objective(o,z):
    clf=F.binary_cross_entropy_with_logits(o[:,:,:5],z[:,:,:5])
    regression=F.smooth_l1_loss(o[:,:,5],z[:,:,5])
    def relative(q):
        return q[:,:,0]+q[:,:,1]-q[:,:,2]-.4*q[:,:,5]
    ranking=-(relative(z).softmax(1)*relative(o).log_softmax(1)).sum(1).mean()
    return clf+regression+.5*ranking

def fit():
    assert not (OUT/'compare.pt').exists()
    u,y,hard=prepare('train')
    v,z,_=prepare('val')
    states=[]
    for seed in [2560,2561,2562,2563,2564]:
        torch.manual_seed(seed)
        net=Comparison()
        net.avg.copy_(u.mean((0,1)));net.std.copy_(u.std((0,1)).clamp_min(.02))
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.05)
        score=np.inf
        for k in range(1,351):
            idx=torch.multinomial(1.+hard.float(),64,replacement=True)
            net.train()
            cost=objective(net(u[idx]),y[idx])
            opt.zero_grad();cost.backward();opt.step()
            if not k%10:
                with torch.no_grad():val=objective(net.eval()(v),z).item()
                if val<score:
                    score=val;state={a:b.clone() for a,b in net.state_dict().items()}
        states.append(state)
    torch.save(states,OUT/'compare.pt')

@torch.no_grad()
def outputs(x,ids,o):
    u=candidates(x,ids)
    preds=[]
    for state in prev.load(OUT/'compare.pt'):
        net=Comparison();net.load_state_dict(state)
        preds.append(net.eval()(u))
    raw=torch.stack(preds).mean(0)
    rel=torch.cat([raw[:,:,:5].sigmoid(),raw[:,:,5:]],2)
    grid=o[1:].permute(1,2,0)[torch.arange(len(x))[:,None],ids]
    other=rel.clone()
    other[:,:,:3]=grid[:,:,:3].sigmoid()
    other[:,:,5]=grid[:,:,3]
    other[:,:,4]=x[:,43].gather(1,ids)
    return rel,other

def change(ids,pred,cfg):
    blend,protect,margin=cfg
    ang,hit,far,small,clear,err=torch.lerp(*pred,blend).unbind(2)
    score=ang+hit-1.5*far+.25*small+protect*clear-.35*err
    score[:,0]+=margin
    order=score.argsort(1,descending=True)
    q=ids.gather(1,order)
    assert torch.equal(q.sort(1).values,ids.sort(1).values)
    certainty=(ang+hit-1.5*far-.35*err).gather(1,order[:,:1])[:,0]
    return q,certainty

def choose_final():
    assert not (OUT/'final.json').exists()
    x,ids,_,y,ok,hard=dev('val')
    o=infer(x)
    pred=outputs(x,ids,o)
    d,ang,hit,miss=labels(y).unbind(1)
    def score(q):
        i=torch.arange(len(q));j=q[:,0]
        e=d[i,j].numpy()
        return np.array([ang[i,j].mean(),hit[i,j].mean(),-miss[i,j].mean(),ok[i,j].float().mean(),
                         (e<1).mean(),-np.median(e),-np.percentile(e,90),-miss[i[hard],j[hard]].mean()])
    base=score(ids)
    trials=[]
    for blend in (0.,.5,1.):
        for protect in (0.,.5,1.5):
            for margin in (0.,.1,.25,.4,.6):
                cfg=[blend,protect,margin]
                q,c=change(ids,pred,cfg)
                gain=score(q)-base
                if torch.equal(q[:,0],ids[:,0]):continue
                value=(gain+np.minimum(gain,0)*1.5)@np.array([6,3,7,1,2,.35,.45,1])
                trials.append((bool(np.all(gain>=0)),value,cfg,gain.tolist()))
    passed,value,cfg,gain=max(trials)
    q,c=change(ids,pred,cfg)
    base=reference(x,ids)
    fc=t.w.read(OUT/'choice.json')['funnel']
    f,w=funnels(x,o,q,base,fc)
    cut=float(c.quantile(.175))
    result=dict(policy=cfg,eligible=passed,validation_change=gain,cut=cut,funnel=fc,
        base=covered(base,y.numpy()).mean(),tight=covered(f,y.numpy()).mean(),wide=covered(w,y.numpy()).mean(),
        areas=[area(b).mean() for b in (base,f,w)],accepted=(c>=cut).float().mean().item())
    print(result)
    save('final.json',result)
if __name__=='__main__':
    torch.set_num_threads(3);fit();choose_final()
