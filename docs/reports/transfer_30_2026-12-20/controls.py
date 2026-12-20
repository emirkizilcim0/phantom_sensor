"""Conditional controls requested by the independent reviewer, outside the primary lock."""
import audit
from t30_fit import *
def cols(d,kind):
    return d['feat'][:,:,list(range(98,103)) if kind=='geometry' else SCAN_COLUMNS+[17,18,19,62,63,64]]

def fit():
    tr=development('train');v=development('val')
    print('pool sizes',*[np.percentile(a['allowed'].sum(1),[0,50,100]) for a in (tr,v)],flush=True)
    mask=torch.tensor(tr['allowed'])
    vy=targets(v);y=targets(tr)
    vm=torch.tensor(v['allowed'])
    history={}
    for kind in ('geometry','expanded'):
        assert not (OUT/(kind+'.pt')).exists()
        x=cols(tr,kind);vx=cols(v,kind)
        mean=x[mask].mean(0);std=x[mask].std(0).clamp_min(.03)
        states=[];log=[]
        for seed in (3001,3011,3021,3031,3041):
            torch.manual_seed(seed)
            net=WideSelector(mean,std)
            opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.045)
            best=np.inf
            for step in range(1,501):
                row=torch.randint(len(x),(32,))
                sel=torch.multinomial(mask[row].float(),31,replacement=True)
                sel=F.pad(sel,(1,0))
                z=net(x[row[:,None],sel])
                target=y[row[:,None],sel]
                cost=loss(z,target,torch.ones_like(sel))
                opt.zero_grad(set_to_none=True);cost.backward();opt.step()
                if step%20==0:
                    with torch.no_grad():
                        val=loss(net(vx),vy,vm).item()
                    if val<best:
                        best=val;epoch=step;state={k:a.clone() for k,a in net.state_dict().items()}
            log.append([seed,epoch,best]);states.append(state)
            print(kind,log[-1],flush=True)
        torch.save(states,OUT/(kind+'.pt'))
        history[kind]=log
    save('review_training.json',history)

@torch.no_grad()
def infer(d,kind):
    out=[]
    for state in torch.load(OUT/(kind+'.pt'),weights_only=True,map_location='cpu'):
        net=WideSelector(state['mean'],state['std'])
        net.load_state_dict(state)
        raw=net.eval()(cols(d,kind))
        z=raw.sigmoid();z[:,:,5]=raw[:,:,5]
        out.append(z.numpy())
    return np.stack(out)

if __name__=='__main__':
    torch.set_num_threads(3);fit()
