"""Secondary development check. Cross-fit the selector itself on earlier OOF features."""
from t30_policy import *
def cross():
    d=development('train')
    mask=torch.tensor(d['allowed'])
    y=targets(d)
    for kind,steps in [('full',350),('scan',260)]:
        x=cols(d,kind)
        for k in range(4):
            path=OUT/f'cv_{kind}_{k}.npz'
            if path.exists(): continue
            with np.load(base.OUT/f'fold{k}.npz') as pack:
                tr=torch.tensor(pack['train']);va=torch.tensor(pack['index'])
            assert not set(tr.numpy()//8)&set(va.numpy()//8)
            xx=x[tr][mask[tr]]
            mean=xx.mean(0);std=xx.std(0).clamp_min(.03)
            out=[]
            for seed in (3051,3061,3071,3081,3091):
                torch.manual_seed(seed+k)
                net=WideSelector(mean,std)
                opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.045)
                for step in range(steps):
                    row=tr[torch.randint(len(tr),(32,))]
                    sel=F.pad(torch.multinomial(mask[row].float(),31,replacement=True),(1,0))
                    z=net(x[row[:,None],sel])
                    cost=loss(z,y[row[:,None],sel],torch.ones_like(sel))
                    opt.zero_grad(set_to_none=True);cost.backward();opt.step()
                with torch.no_grad():
                    raw=net.eval()(x[va])
                    p=raw.sigmoid();p[:,:,5]=raw[:,:,5]
                    out.append(p.numpy())
            np.savez_compressed(path,index=va.numpy(),pred=np.stack(out))
            print(kind,k,len(va),flush=True)
if __name__=='__main__':
    torch.set_num_threads(3);cross()
