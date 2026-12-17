"""V6 spatial training. Network inputs are three listens, online LiDAR and robot/Tx poses."""
import torch
from torch import nn
import torch.nn.functional as F
from model_v6 import CSIEncoder

GRID=24
WIDTH=14.4
D=16


def centres():
    v=(torch.arange(GRID)+.5-GRID/2)*(WIDTH/GRID)
    y,x=torch.meshgrid(v,v,indexing='ij')
    return torch.stack([x,y],-1).reshape(-1,2)


def bins(xy):
    ij=((xy+WIDTH/2)*(GRID/WIDTH)).floor().long()
    return ij[:,1]*GRID+ij[:,0]


class Spatial(nn.Module):
    """Same cell classifier at all map locations, supervised by occupied target coordinates."""
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.register_buffer('xy',centres())
        self.local=nn.Sequential(nn.Conv2d(3,12,3,padding=1),nn.GELU(),
                                 nn.Conv2d(12,8,3,padding=1),nn.GELU())
        self.score=nn.Sequential(nn.Linear(18,24),nn.SiLU(),nn.Linear(24,16),nn.SiLU(),nn.Linear(16,1))

    def features(self,maps,poses):
        xy=self.xy[None].expand(len(poses),-1,-1)
        dif=(xy[:,:,None]-poses[:,None])/4
        loc=self.local(maps).flatten(2).transpose(1,2)
        if self.kind=='map':
            dif=torch.zeros_like(dif)
        if self.kind=='geometry':
            loc=torch.zeros_like(loc)
        return torch.cat([xy/4,dif.flatten(2),loc],-1)

    def forward(self,maps,poses):
        return self.score(self.features(maps,poses)).squeeze(-1)


class SharedCSI(nn.Module):
    """Learn the same temporal filters across subcarriers and across stops."""
    def __init__(self):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv2d(1,8,(9,3),stride=(4,2),padding=(4,1)),nn.SiLU(),
                                nn.Conv2d(8,12,(7,3),stride=(3,2),padding=(3,1)),nn.SiLU(),
                                nn.Conv2d(12,16,(5,3),stride=(2,1),padding=(2,1)),nn.SiLU())
        self.embed=nn.Sequential(nn.Linear(32,32),nn.SiLU(),nn.Linear(32,D),nn.LayerNorm(D))

    def forward(self,x):
        x=x-x.mean(-1,keepdim=True)
        h=self.conv(x[:,None]).flatten(2)
        return self.embed(torch.cat([h.mean(2),h.std(2)],1))


class Radio(nn.Module):
    """One learned logit correction per cell, conditional on all three observations."""
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        if kind=='shared':
            self.enc=SharedCSI()
        else:
            self.enc=CSIEncoder(d=D,ch=24,gdim=16)
            self.pose=nn.Sequential(nn.Linear(4,16),nn.SiLU(),nn.Linear(16,16))
            self.norm=nn.LayerNorm(D)
        self.query=nn.Sequential(nn.Linear(18,32),nn.SiLU(),nn.Linear(32,24))
        self.key=nn.Sequential(nn.Linear(3*D,48),nn.SiLU(),nn.Dropout(.1),nn.Linear(48,24))
        self.strength=nn.Linear(24,1)

    def forward(self,x,poses,features):
        if self.kind=='shared':
            code=self.enc(x.flatten(0,1))
        else:
            g=torch.cat([poses[:,:3],poses[:,3:4].expand(-1,3,-1)],-1)/4
            code=self.norm(self.enc(x.flatten(0,1),self.pose(g.flatten(0,1))))
        h=self.key(code.reshape(len(x),-1))
        # Static map predictions are cached. A learned gate scales the observation-dependent update.
        q=self.query(features)
        return torch.bmm(q,h[:,:,None]).squeeze(-1)*torch.sigmoid(self.strength(h))


class CSIOnly(nn.Module):
    """V6 three-listen reference regressor with no pose or map input."""
    def __init__(self):
        super().__init__()
        self.encoder=CSIEncoder()
        self.readout=nn.Sequential(nn.Linear(192,128),nn.LayerNorm(128),nn.GELU(),
                                   nn.Linear(128,96),nn.GELU(),nn.Linear(96,2))

    def forward(self,x):
        e=self.encoder(x.flatten(0,1),x.new_zeros(3*len(x),32))
        return 4*self.readout(e.reshape(len(x),-1))


def transformed(ds):
    """Four quadrants. A longitudinal reflection also reverses the order of the stops."""
    poses=ds['poses']
    mats=F.avg_pool2d(ds['maps'],4)
    signs=poses.new_tensor([[1,1],[1,-1],[-1,1],[-1,-1]])
    maps=torch.stack([mats,mats.flip(2),mats.flip(3),mats.flip((2,3))])
    both=poses[None]*signs[:,None,None]
    both[2:,:,:3]=both[2:,:,:3].flip(2)
    return maps,both,signs


def to_canonical(logits,version):
    img=logits.reshape(-1,GRID,GRID)
    if version&1:
        img=img.flip(1)
    if version&2:
        img=img.flip(2)
    return img.flatten(1)
