"""Fit and validate on previous development buildings only."""
import json,sys
import numpy as np
import torch
from torch.nn import functional as F
import t26_eval as ref
from t26_fit import dev,predict,target,objective,tf,t,s,encode,registered
from t25_fit import G
from models.unified_sector import UnifiedSector,spatial_input,polar_logits
from t26_sectors import area,options,arc_sums,polar,covered,reference,XY
OUT=ref.OUT.parent/'transfer_28'
BASE=ref.BASE.parent/'transfer_28'
def save(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,default=float,allow_nan=False))

def data(part):
    x,ids,_,y,ok,hard=dev(part)
    if part=='train':
        packs=[np.load(OUT.parent/'transfer_27'/f'oof_{k}.npz') for k in range(4)]
        ix=np.concatenate([p['index'] for p in packs])
        assert np.array_equal(np.sort(ix),np.arange(len(y)))
        assert np.array_equal(np.concatenate([p['ids'] for p in packs])[ix.argsort()],ids.numpy())
        p=np.concatenate([p['posterior'] for p in packs])[ix.argsort()]
    else:
        assert part=='val'
        p=predict(x)
    return spatial_input(x,torch.tensor(p).float()),ids,y,ok,hard,p

def cost(net,x,y,ok):
    density,safe,hit,near,far,err=net(x)
    d=(G-y[:,None]).norm(dim=2)
    endpoint=-(density.log_softmax(1)*(-d.square()/.55).softmax(1)).sum(1)
    angular=objective(polar_logits(density),target(y))
    def bce(a,b):return F.binary_cross_entropy_with_logits(a,b.float(),reduction='none')
    weight=.35+x[:,9]+x[:,12]
    cells=2.2*bce(safe,ok)+1.5*bce(hit,d<2)+bce(near,d<1)+2*bce(far,d>6)+F.smooth_l1_loss(err,d/4,reduction='none')
    return (endpoint*.5+angular*.5+(cells*weight).mean(1)).mean()

def fit():
    assert not (OUT/'weights.pt').exists()
    x,_,y,ok,h,_=data('train')
    v,_,a,b,_,_=data('val')
    states=[];history=[]
    for seed in (2801,2811,2821,2831):
        torch.manual_seed(seed)
        net=UnifiedSector()
        opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.03)
        best=np.inf
        for step in range(1,451):
            i=torch.multinomial(1.+.4*h.float(),24,replacement=True)
            q=torch.cat([x[i],ok[i,None].float()],1).unflatten(2,(24,24))
            label=y[i].clone()
            for j in (0,1):
                if torch.rand(())<.5:
                    q=q.flip(-1-j);label[:,j]*=-1
            if torch.rand(())<.5:
                q=q.transpose(-1,-2);label=label.flip(1)
            q=q.flatten(2)
            loss=cost(net,q[:,:45],label,q[:,45])
            opt.zero_grad();loss.backward();opt.step()
            if step%25==0:
                with torch.no_grad():value=cost(net,v,a,b).item()
                if value<best:
                    best=value;epoch=step
                    state={k:w.clone() for k,w in net.state_dict().items()}
        states.append(state);history.append([seed,epoch,best]);print(history[-1],flush=True)
    torch.save(states,OUT/'weights.pt')
    save('training.json',history)

@torch.no_grad()
def infer(x):
    results=[]
    for state in torch.load(OUT/'weights.pt',weights_only=True,map_location='cpu'):
        net=UnifiedSector()
        net.load_state_dict(state)
        results.append(net.eval()(x))
    z=torch.stack(results).mean(0)
    p=polar_logits(z[0])
    return z,p.flatten(1).softmax(1).view_as(p).double().numpy()

if __name__=='__main__':
    torch.set_num_threads(3);fit()
