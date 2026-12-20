"""Fine clearance branch and local corrections. Train only on training-view labels."""
from t28_policy import *
from torch import nn
import t24_fit as old
from t28_labels import grid,labels

class FineClearance(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('coord',G.T.reshape(1,2,24,24)/7)
        self.stem=nn.Sequential(nn.Conv2d(8,20,3,padding=1),nn.SiLU(),nn.Conv2d(20,20,3,padding=1),nn.SiLU())
        self.context=nn.Sequential(nn.Conv2d(20,20,3,dilation=3,padding=3),nn.SiLU(),
                                   nn.Conv2d(20,16,3,dilation=6,padding=6),nn.SiLU())
        self.head=nn.Sequential(nn.Conv2d(36,32,1),nn.SiLU(),nn.Conv2d(32,16,1),nn.PixelShuffle(4))
    def forward(self,scan):
        x=self.stem(torch.cat([scan,self.coord.expand(len(scan),-1,-1,-1)],1))
        return self.head(torch.cat([x,self.context(x)],1))[:,0]

def micro_fit():
    assert not (OUT/'micro.pt').exists()
    train=old.views()[0]
    y=torch.tensor(np.load(BASE/'micro.npz')['clear']).float()
    val=old.old('val')[0]
    tags=[]
    for row in t.w.read(tf.OUT/'val.json'):
        with np.load(tf.BASE/(row['name']+'.npz')) as z:
            tags.append(labels(z['origin'],z['res'],z['clear'],z['s']))
    tags=torch.tensor(np.stack(tags)).float()
    states=[]
    for seed in (2851,2861,2871):
        torch.manual_seed(seed)
        net=FineClearance()
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.02)
        best=np.inf
        for step in range(1,801):
            ix=torch.randint(len(y),(32,))
            a,b=train[ix],y[ix]
            for j in (-1,-2):
                if torch.rand(())<.5:a,b=a.flip(j),b.flip(j)
            if torch.rand(())<.5:a,b=a.transpose(-1,-2),b.transpose(-1,-2)
            loss=F.binary_cross_entropy_with_logits(net(a),b)
            opt.zero_grad();loss.backward();opt.step()
            if step%50==0:
                with torch.no_grad():metric=F.binary_cross_entropy_with_logits(net(val),tags).item()
                if metric<best:
                    epoch=step;best=metric;state={k:q.clone() for k,q in net.state_dict().items()}
        print(seed,epoch,best,flush=True)
        states.append(state)
    torch.save(states,OUT/'micro.pt')

@torch.no_grad()
def fine(scan):
    probs=[]
    for state in torch.load(OUT/'micro.pt',weights_only=True,map_location='cpu'):
        net=FineClearance()
        net.load_state_dict(state)
        for j in ([],[-1],[-2],[-1,-2]):
            probs.append(net(scan.flip(j)).flip(j).sigmoid())
    return torch.stack(probs).mean(0).numpy()

if __name__=='__main__':
    torch.set_num_threads(3);micro_fit()
