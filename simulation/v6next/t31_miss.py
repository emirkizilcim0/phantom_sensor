"""Predict a miss at 20.24 seconds. No fourth observation enters this model."""
from t31_features import *
from models.funnel_revisit import Decision
from scipy.stats import rankdata

def auc(y,p):
    y=np.asarray(y,bool);a=y.sum();b=len(y)-a
    if min(a,b)==0:return np.nan
    return float((rankdata(p)[y].sum()-a*(a+1)/2)/(a*b))

def report(y,p):
    return dict(auc=auc(y,p),rate=float(y.mean()),predicted=float(p.mean()),brier=float(((p-y)**2).mean()),
                ece=float(sum(abs((p-y)[np.minimum((p*5).astype(int),4)==i].sum()) for i in range(5))/len(y)))

def summarize(pre):
    fs=pre['fs'];x=pre['x'];p=pre['p']
    pts=XY[pre['ids']].astype(float)
    sector=mass_mask(fs)
    mass=(p*sector).sum((1,2))
    mask=covered(np.repeat(fs,len(XY),axis=0),np.tile(XY.astype(float),(len(fs),1))).reshape(len(fs),-1)
    inside_grid=torch.tensor(mask).float()
    radius=np.linalg.norm(pts,axis=-1)
    direction=np.arctan2(pts[:,:,1],pts[:,:,0])
    gap=np.abs(np.angle(np.exp(1j*(direction-fs[:,:1]))))
    conf=(p*np.log(p.clip(1e-20))).sum((1,2))
    support=np.stack([p.max((1,2)),p.sum(1).max(1),p.sum(2).max(1),conf],1)
    prior=(4*x[:,36]).softmax(1)
    a=torch.tensor(np.column_stack([mass,fs[:,1:],area(fs),support,radius,gap])).float()
    local=x.transpose(1,2)[torch.arange(len(x))[:,None],torch.tensor(pre['ids'])]
    def pool(w):
        return (x*w[:,None]).sum(-1)/w.sum(1,keepdim=True).clamp_min(.0001)
    # No room ids, truth, trajectory labels or future observations.
    amount=torch.stack([(prior*inside_grid).sum(1),(prior*x[:,43]).sum(1),inside_grid.mean(1)],1)
    small=torch.cat([a,amount,local[:,0,[30,31,32,33,34,35,36,38,39,40,41,42,43]]],1)
    full=torch.cat([small,local.mean(1),pool(prior),pool(inside_grid*prior)-pool((1-inside_grid)*prior)],1)
    return small,full

def train_net(x,y,seed,steps,width=12):
    torch.manual_seed(seed)
    net=Decision(x.mean(0),x.std(0).clamp_min(.005),y.shape[1],width)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.08)
    for _ in range(steps):
        i=torch.randint(len(x),(48,))
        loss=F.binary_cross_entropy_with_logits(net(x[i]),y[i])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return net.eval().state_dict()

@torch.no_grad()
def ensemble(states,x):
    ans=[]
    for st in states:
        net=Decision(st['mean'],st['std'],len(st['head.3.bias']),len(st['head.0.bias']))
        net.load_state_dict(st)
        ans.append(net.eval()(x).sigmoid())
    return torch.stack(ans).mean(0).numpy()

def fold(k):
    with np.load(prev.OUT/f'fold{k}.npz') as a:
        tr=a['train'];va=a['index']
    assert not set(tr//8)&set(va//8)
    return tr,va

def miss(pre):
    m=torch.load(OUT/'miss.pt',map_location='cpu',weights_only=True)
    return ensemble(m['states'],summarize(pre)[m['index']])[:,0]

def fit():
    assert not (OUT/'miss.pt').exists()
    datasets=[]
    for part in ('train','val'):
        pre=dev_cache(part,'pre')
        truth=dev_cache(part,'labels')
        y=~inside(pre['fs'],truth['now'])
        datasets.append((summarize(pre),y))
    (x,y),(v,w)=datasets
    labels=torch.tensor(y[:,None]).float()
    candidates=[]
    for idx in (0,1):
        for steps in (35,100,220):
            states=[train_net(x[idx],labels,3100+k,steps) for k in range(5)]
            q=ensemble(states,v[idx])[:,0]
            r=report(w,q)
            candidates.append((r['auc']-.7*r['brier'],idx,steps,r,states))
    _,idx,steps,metrics,states=max(candidates,key=lambda a:a[0])
    oof=np.full(len(y),np.nan)
    for k in range(4):
        tr,va=fold(k)
        members=[train_net(x[idx][tr],labels[tr],3130+k*5+j,steps) for j in range(4)]
        oof[va]=ensemble(members,x[idx][va])[:,0]
    assert np.isfinite(oof).all()
    torch.save(dict(index=idx,states=states),OUT/'miss.pt')
    np.save(OUT/'miss_cross.npy',oof)
    val=dict(selected=[idx,steps],training_cross=report(y,oof),validation=metrics,
             trials=[[a,b,r] for _,a,b,r,_ in candidates])
    save('miss_val.json',val)
    print(val['training_cross'],metrics,idx,steps)
if __name__=='__main__':
    torch.set_num_threads(3);fit()
