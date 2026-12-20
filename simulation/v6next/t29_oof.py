"""Cross-fit both the T24 clearance head and the T26 sector posterior by building."""
from t26_fit import *
import t24_fit as old
import t24_policy as rank
from models.human_feasibility import HumanFeasibility
OUT=OUT.parent/'transfer_29'

def clearance(x,y,scan,seed):
    torch.manual_seed(seed)
    model=HumanFeasibility()
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.015)
    for _ in range(640):
        idx=torch.randint(len(x),(32,))
        z=torch.cat([x[idx],y[idx].view(-1,2,24,24)],1)
        for dim in (-1,-2):
            if torch.rand(())<.5:z=z.flip(dim)
        if torch.rand(())<.5:z=z.transpose(-1,-2)
        loss=old.objective(model(z[:,:6]),z[:,6:].flatten(2))
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    with torch.no_grad():
        return torch.stack([model(scan.flip(d)).view(-1,2,24,24).flip(d).flatten(2).sigmoid()
                            for d in ([],[-1],[-2],[-1,-2])]).mean(0)

def build():
    cfg=t.w.read(old.OUT/'choice.json')
    assert cfg['primary']=='rank'
    scan,label,items=old.old('train')
    a,b=old.views()
    with np.load(old.BASE/'views.npz') as f:owner=np.repeat(np.arange(len(scan)),f['counts'])
    y,idx,raw,hard=rank.pack(items)
    x=torch.cat([a[1]['x36'] for a in items]).half().float()
    folds=np.random.default_rng(2900).permutation(len(scan))%4
    hot=target(y)
    for k in range(4):
        path=OUT/f'fold{k}.npz'
        if path.exists():continue
        tr=torch.tensor(np.where(np.repeat(folds,8)!=k)[0])
        va=torch.tensor(np.where(np.repeat(folds,8)==k)[0])
        assert not set((tr//8).tolist())&set((va//8).tolist())
        xx=torch.cat([a[folds[owner]!=k],scan[folds!=k]])
        yy=torch.cat([b[folds[owner]!=k],label[folds!=k]])
        prob=clearance(xx,yy,scan,2900+k).repeat_interleave(8,0)
        ids=rank.apply(idx,raw,prob,cfg['rank']['policy'])
        features=torch.cat([x,raw.transpose(0,1)/4,prob],1)
        assert features.shape==(len(y),44,576)
        seq=polar_features(features)
        pred=[]
        for seed,steps in [(2910,200),(2920,300)]:
            torch.manual_seed(seed+k)
            net=PolarNet()
            opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.035)
            for step in range(steps):
                i=tr[torch.multinomial(1.+hard[tr].float()*.5,24,replacement=True)]
                v,h=seq[i],hot[i]
                if torch.rand(())<.5:v,h=v.flip(3),h.flip(2)
                cost=objective(net(v),h).mean()
                opt.zero_grad(set_to_none=True);cost.backward();opt.step()
            with torch.no_grad():
                v=seq[va];z=(net(v)+net(v.flip(3)).flip(2))*.5
                pred.append(z.flatten(1).softmax(1).view(-1,R,A))
        p=torch.stack(pred).mean(0).double().numpy()
        np.savez_compressed(path,index=va.numpy(),posterior=p,ids=ids[va].numpy(),prob=prob[va].numpy(),train=tr.numpy())
        print('fold',k,len(va),flush=True)
if __name__=='__main__':
    torch.set_num_threads(3);build()
