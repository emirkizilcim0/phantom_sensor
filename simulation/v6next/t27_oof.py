"""Building-held-out T26 predictions for training the priority head."""
from t26_fit import *
from t26_sectors import funnels
OUT=OUT.parent/'transfer_27'
def fit_oof():
    x,ids,_,y,_,hard=dev('train')
    seq=polar_features(x)
    hot=target(y)
    folds=np.random.default_rng(2700).permutation(len(y)//8)%4
    for k in range(4):
        path=OUT/f'oof_{k}.npz'
        if path.exists():continue
        tr=torch.tensor(np.where(np.repeat(folds,8)!=k)[0])
        va=torch.tensor(np.where(np.repeat(folds,8)==k)[0])
        assert not set((tr//8).tolist())&set((va//8).tolist())
        pred=[]
        for seed,steps in [(2701,200),(2711,300)]:
            torch.manual_seed(seed+k)
            net=PolarNet()
            opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.035)
            for step in range(steps):
                idx=tr[torch.multinomial(1.+hard[tr].float()*.5,24,replacement=True)]
                a,b=seq[idx],hot[idx]
                if torch.rand(())<.5:a,b=a.flip(3),b.flip(2)
                cost=objective(net(a),b).mean()
                opt.zero_grad(set_to_none=True);cost.backward();opt.step()
            with torch.no_grad():
                a=seq[va];z=(net(a)+net(a.flip(3)).flip(2))*.5
                pred.append(z.flatten(1).softmax(1).view(-1,R,A))
        p=torch.stack(pred).mean(0).double().numpy()
        np.savez_compressed(path,index=va.numpy(),posterior=p,ids=ids[va].numpy(),**funnels(p,x[va],ids[va]))
        print('fold',k,len(va),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2);fit_oof()
