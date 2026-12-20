"""Transfer 29. Learned joint hit and correction risk, without scene access."""
import torch
from torch import nn
from torch.nn import functional as F

class JointCorrection(nn.Module):
    """Candidate zero is the incumbent. Estimate wins and losses against it."""
    def __init__(self,mean,scale):
        super().__init__()
        self.register_buffer('mean',mean)
        self.register_buffer('scale',scale)
        self.shared=nn.Sequential(nn.Linear(len(mean),40),nn.SiLU(),nn.Linear(40,24),nn.SiLU())
        # clear & close, clear, close, >6 m, <1 m, expected distance, unique hit
        self.quality=nn.Linear(24,7)
        self.pair=nn.Sequential(nn.Linear(72,24),nn.SiLU(),nn.Linear(24,6))

    def forward(self,x):
        u=((x-self.mean)/self.scale).clamp(-5,5)
        h=self.shared(u)
        ref=h[:,:1].expand_as(h)
        return torch.cat([self.quality(h),self.pair(torch.cat([h,ref,h-ref],2))],2)

def make_features(x,grid,points,alternatives):
    """Interpolate learned spatial scores and summarize neighboring support."""
    # 45 channels from the joint training stack, including a cross-fitted polar map.
    v=x.unflatten(-1,(24,24))
    pooled=F.avg_pool2d(v,5,1,2,count_include_pad=False)
    def interp(m):
        return F.grid_sample(m,points[:,None]/6.9,align_corners=True,
                             padding_mode='border')[:,:,0].transpose(1,2)
    near=interp(v)
    context=interp(pooled)
    # Support from several spatial resolutions of the T19 and T26 distributions.
    densities=(4*x[:,[36,44]]).softmax(2)
    potential=[]
    for pt,p in zip(points.split(32),densities.split(32)):
        r=torch.cdist(pt,grid)
        potential.append(torch.cat([torch.bmm(((a-r)*7).sigmoid(),p.transpose(1,2))
                                     for a in (1.,2.,4.,6.)],2))
    support=torch.cat(potential)
    distance=points.norm(dim=-1,keepdim=True)
    sep=torch.cdist(points,alternatives).amin(2,keepdim=True)
    return torch.cat([near,context,support,distance,sep],2)
