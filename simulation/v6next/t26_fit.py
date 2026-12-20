"""Development only. Learn angular/radial probability and multi-scale sector coverage."""
from t25_fit import dev,prev,t,tf,s,encode,registered
from models.split_funnel import PolarNet,A,R,polar_features
import numpy as np
import json,torch
from torch.nn import functional as F

OUT=prev.OUT.parent/'transfer_26'
BASE=prev.BASE.parent/'transfer_26'
def save(name,d):
    (OUT/name).write_text(json.dumps(d,indent=2,default=float,allow_nan=False))

def target(y):
    j=(torch.atan2(y[:,1],y[:,0])*A/(2*torch.pi)).floor().long()%A
    r=(y.norm(dim=1)*2).long()
    assert r.max()<R
    hot=F.one_hot(r*A+j,A*R).view(-1,R,A).float()
    return hot

def objective(z,hot):
    logp=z.flatten(1).log_softmax(-1).view_as(hot)
    p=logp.exp()
    ce=-(logp*hot).flatten(1).sum(1)
    radial=((p-hot).sum(2).cumsum(1)**2).sum(1)
    def arc(error,width):
        v=F.pad(error.unsqueeze(1),(width-1,0),mode='circular').cumsum(2)
        return (v[:,:,width:]-v[:,:,:-width]).square().mean((1,2))
    angle=(p-hot).sum(1)
    return ce+.45*radial+2*arc(angle,13)+2*arc(angle,29)

def train():
    assert not (OUT/'weights.pt').exists()
    def split(part):
        x,_,_,y,_,hard=dev(part)
        return polar_features(x),target(y),hard
    x,h,hard=split('train')
    v,u,matched=split('val')
    states=[];log=[]
    for seed in (2601,2611,2621,2631):
        torch.manual_seed(seed)
        net=PolarNet()
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.035)
        best=float('inf')
        for step in range(1,401):
            idx=torch.multinomial(1.+hard.float()*.5,24,replacement=True)
            a,b=x[idx],h[idx]
            if torch.rand(())<.5:a,b=a.flip(3),b.flip(2)
            cost=objective(net(a),b).mean()
            opt.zero_grad();cost.backward();opt.step()
            if step%25==0:
                with torch.no_grad():
                    val=objective((net(v)+net(v.flip(3)).flip(2))/2,u)
                    metric=.7*val[~matched].mean().item()+.3*val[matched].mean().item()
                if metric<best:
                    best=metric;epoch=step
                    state={k:q.clone() for k,q in net.state_dict().items()}
        states.append(state);log.append([seed,epoch,best]);print(log[-1],flush=True)
    torch.save(states,OUT/'weights.pt')
    save('training.json',log)

@torch.no_grad()
def predict(x):
    a=polar_features(x)
    out=[]
    for state in prev.load(OUT/'weights.pt'):
        net=PolarNet();net.load_state_dict(state);net.eval()
        z=(net(a)+net(a.flip(3)).flip(2))*.5
        out.append(z.flatten(1).softmax(1).view(-1,R,A))
    return torch.stack(out).mean(0).double().numpy()

if __name__=='__main__':
    torch.set_num_threads(3);train()
