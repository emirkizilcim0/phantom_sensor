"""CPU-only T26 search. No simulator or dataset imports, no full room inputs."""
from pathlib import Path
import json
import numpy as np
import torch
from torch.nn import functional as F
from models.split_funnel import PolarNet,polar_features,A,R
from models.directional_search import bins,AxisNet,JointSearch,rank
from models.focus_search import FocusSearch
from models.risk_fusion import RiskFusion,inputs
from models.human_feasibility import HumanFeasibility
from models.walk_sensing import XY,sector

HOME=Path(__file__).resolve().parents[1]/'slam_out/v6_next'
def polar(x):return np.arctan2(x[...,1],x[...,0]),np.linalg.norm(x,axis=-1)
def diff(a,b):return abs((a-b+np.pi)%(2*np.pi)-np.pi)

def display_heat(p):
    """Bilinearly sample probability density on the dashboard's 24 x 24 grid."""
    a,r=polar(XY.astype(float))
    u=a*A/(2*np.pi)-.5
    v=np.clip(2*r-.5,0,R-1)
    j=np.floor(u).astype(int)
    i=np.floor(v).astype(int)
    density=p/(np.arange(R)[:,None]+.5)
    def row(k):
        return density[k,j%A]*(1-(u-j))+density[k,(j+1)%A]*(u-j)
    heat=np.where(r<=R/2,row(i)*(1-(v-i))+row(np.minimum(i+1,R-1))*(v-i),0.)
    return heat/heat.sum()

# Frozen T26 display decoder. The study scripts mutate the simulator's area
# directory at import, so keep the runtime independent and test parity on replay.
from functools import lru_cache
STEP=360/A
WIDTH=np.arange(30,151,15)
START=np.arange(A)
ANGLE=np.deg2rad(START[None,:]*STEP+WIDTH[:,None]/2)
NEAR=np.arange(0,6.76,.25)
SPLITS=np.array([.30,.40,.50,.60,.70,.80])
GAP=10
@lru_cache(None)
def compat():
    center=ANGLE.flatten();w=np.repeat(WIDTH,A)
    return diff(center[:,None],center)>=np.deg2rad((w[:,None]+w)/2+GAP)-1e-12

def weights(low,high):
    # Uniform density within each polar cell for partial boundary cells.
    r=np.arange(R)*.5
    return ((np.minimum((r+.5)**2,high[...,None]**2)-np.maximum(r**2,low[...,None]**2)).clip(min=0)/(r+.25))

def arc_sums(p):
    cumulative=np.pad(np.tile(p,(1,2)).cumsum(1),((0,0),(1,0)))
    return cumulative[:,START[None]+(WIDTH/STEP).astype(int)[:,None]].transpose(1,2,0)-cumulative[:,START].T[None,:,:]

def options(arcs,budget,center=None):
    lo=np.broadcast_to(NEAR,(len(WIDTH),len(NEAR)))
    size=2*budget/np.deg2rad(WIDTH[:,None])
    if center is not None:
        theta,r=center
        lo=lo.clip(np.sqrt(np.maximum(0,r*r-size)),r)
    hi=np.sqrt(lo**2+size)
    mass=arcs@weights(lo,hi).transpose(0,2,1)
    best=mass.argmax(2)
    j=np.arange(len(WIDTH))[:,None]
    val=mass[j,START,best]
    if center is not None:
        val=np.where(diff(ANGLE,theta)<=np.deg2rad(WIDTH[:,None]/2)+1.e-12,val,-np.inf)
    f=np.stack([ANGLE,np.broadcast_to(WIDTH[:,None],ANGLE.shape),lo[j,best],hi[j,best]],2)
    return val.ravel(),f.reshape(-1,4)

def decode(p,budget,first):
    center=polar(first.astype(float))
    arcs=arc_sums(p)
    v,f=options(arcs,budget,center)
    one=f[v.argmax()]
    candidates=[]
    for fraction in SPLITS:
        u,a=options(arcs,budget*fraction,center)
        v,b=options(arcs,budget*(1-fraction))
        i=np.flatnonzero(np.isfinite(u))
        z=np.where(compat()[i],u[i,None]+v,-np.inf)
        j,k=np.unravel_index(z.argmax(),z.shape)
        assert np.isfinite(z[j,k])
        candidates.append((z[j,k],a[i[j]],b[k]))
    _,left,right=max(candidates,key=lambda row:row[0])
    low=NEAR
    high=np.sqrt(low**2+budget/np.pi)
    k=(weights(low,high)@p.sum(1)).argmax()
    return np.stack([one,left,right,[0.,360.,low[k],high[k]]])


def load(n,name):
    path=HOME/f'transfer_{n}'/name
    if name.endswith('.json'):return json.loads(path.read_text())
    return torch.load(path,weights_only=True,map_location='cpu')

def ensemble(weights,make):
    result=[]
    for state in weights:
        net=make()
        net.load_state_dict(state)
        result.append(net.eval())
    return result

class DualFunnel:
    """Share the existing T12 encoder history. Run only on three completed listens."""
    def __init__(self):
        self.focus=ensemble(load(14,'focus.pt')['full'],FocusSearch)
        self.mix=load(14,'choice.json')['full'][0]
        self.risk=ensemble(load(15,'risk.pt'),RiskFusion)
        w=load(19,'weights.pt')
        self.axes=[ensemble(w[k],lambda:AxisNet(k=='direction')) for k in ('direction','range')]
        self.joint=ensemble(w['joint'],JointSearch)
        self.params=load(19,'choice.json')['params']
        self.boundary=ensemble(load(24,'weights.pt')['scan'],HumanFeasibility)
        self.rule=load(24,'choice.json')['rank']['policy']
        self.nets=ensemble(load(26,'weights.pt'),PolarNet)

    def fields(self,mobile,z):
        b,v,r,f,tx,t,scan=z
        p12=torch.stack([net(b,v,r,f,tx,t)[0][:,-1] for net in mobile.models]).mean(0).softmax(1)
        focus=torch.stack([torch.stack(net(b,v,r,f,tx)) for net in self.focus]).mean(0)
        p14=(self.mix*focus[0]+(1-self.mix)*b[:,-1]).softmax(1)
        x=inputs(p12,p14,focus,v,tx,mobile.decoder)
        grid=torch.tensor(XY).view(1,1,24,24,2)
        coords=grid+(tx-tx[:,-1:])[:,:,None,None]
        def align(a):
            return F.grid_sample(a.flatten(0,1),coords.flatten(0,1)/6.9,align_corners=True).reshape(len(b),-1,576)
        risk=torch.stack([torch.stack(net(x)) for net in self.risk]).mean(0)
        aux=torch.stack([risk[1].sigmoid(),risk[2].sigmoid(),risk[3].sigmoid(),risk[4]/2],1)
        scan=align(scan)
        x=torch.cat([x,align(r.unflatten(2,(1,24,24)).clamp(-4,4)),
                     align(((b.unflatten(2,(1,24,24))+6)/4).clamp(-3,2)).flip(1),scan,aux],1)
        parts=[x]
        for i,nets in enumerate(self.axes):
            logits,near,far=torch.stack([torch.stack(net(x)) for net in nets]).mean(0)
            j=bins(grid.reshape(-1,2),i==0)
            parts.append(torch.stack([logits.log_softmax(1)[:,j]/4,near.sigmoid()[:,j],far.sigmoid()[:,j]],1))
        x=torch.cat(parts,1)
        raw=torch.stack([torch.stack(net(x)) for net in self.joint]).mean(0)
        ids,_=rank(raw,mobile.decoder,self.params)
        raw=raw.half().float()
        prob=torch.stack([net(scan.view(-1,6,24,24)).sigmoid() for net in self.boundary]).mean(0)
        _,alpha,cut,weight=self.rule
        safe=prob[:,0].lerp(prob[:,1],alpha).clamp_min(1e-5)
        heat=raw[0].softmax(-1)
        mass=mobile.decoder.cover(heat*safe).clamp_min(1e-8)
        value=mass.log()+.3*F.logsigmoid(raw[2])-2*(raw[3].sigmoid()+.25*raw[5])-.3*raw[4].sigmoid()+weight*safe.log()
        order=torch.arange(3).expand_as(ids).clone()
        order.scatter_(1,value.gather(1,ids).argmax(1,keepdim=True),-1)
        ids=torch.where(safe.gather(1,ids[:,:1])<cut,ids.gather(1,order.argsort(1)),ids)
        return torch.cat([x.half().float(),raw.transpose(0,1)/4,prob],1),ids,heat

    @torch.inference_mode()
    def predict(self,mobile,scans):
        assert len(mobile.history)==len(scans)==3
        *fields,times=zip(*mobile.history)
        times=torch.tensor(times,dtype=torch.float64)
        z=[torch.stack(q,1) for q in fields]+[(times-times[0]).float()[None],torch.stack(list(scans))[None]]
        x,ids,heat=self.fields(mobile,z)
        a=polar_features(x)
        preds=[]
        for net in self.nets:
            logits=(net(a)+net(a.flip(3)).flip(2))*.5
            preds.append(logits.flatten(1).softmax(1).view(-1,R,A))
        p=torch.stack(preds).mean(0)[0].double().numpy()
        xy=XY[ids[0].numpy()]
        heat=heat[0].numpy()
        original=sector(heat,xy[0])
        budget=np.deg2rad(original['width_deg'])*(original['far']**2-original['near']**2)/2
        # One walker, one connected sector using the original area budget.
        a,r=polar(xy[0].astype(float))
        score,bank=options(arc_sums(p),budget,(a,r))
        d,w,l,h=bank[score.argmax()]
        # Keep edge points inside even after translation to world coordinates.
        if diff(d,a)>=np.deg2rad(w/2)-1e-9:
            d+=np.sign(np.sin(a-d))*1e-9
        sq=2*budget/np.deg2rad(w)
        l=np.clip(l,np.sqrt(max(0.,(r+1e-8)**2-sq)),r-1e-8)
        return xy,display_heat(p),[dict(direction=d,width_deg=w,near=l,far=np.sqrt(l*l+sq))]
