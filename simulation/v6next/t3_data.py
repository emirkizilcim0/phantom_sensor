"""Matched receiver simulations. Fresh buildings remain separate from checkpoint selection."""
from copy import copy
import torch
import numpy as np
import t2_lib as TL
from t3_search import center,OUT,read
from t3_body import segments

def rooms_for(part,*,root=OUT,manifest='new.json'):
    if part in ('new','extra'):
        rooms=[]
        for name,r in read(root/manifest).items():
            if r['part']!=part:continue
            def z(key):
                with np.load(root/'paths'/f'{key}.npz') as a:return dict(a)
            c=z('T_'+name+'_c')
            route=r['routes']['DIV5']
            t=route['stops']
            win=np.array([[w['k0'],w['k1']] for w in route['windows']])
            def rays(a,k):return np.stack([TL.L._rows(a[f'{k}/{q}']) for q in range(r['n'])])
            out=np.stack([rays(z(f'S_{name}_{s}'),'out') for s in t])
            empty=np.stack([TL.L.D.empty_cfr((c if s=='c' else z(f'E_{name}_{s}'))['txrx']) for s in t])
            rooms.append(dict(room=name,inc=rays(c,'inc'),out=out,empty=empty,
                maps=np.load(root/'buildings'/f'maps_{name}.npz')['DIV5'],
                stops=np.array([r['stops'][s] for s in t])-TL.SHIFT,tx=np.array(r['tx'])-TL.SHIFT,
                t_end=win[:,1]/100.,windows=win,positions=np.asarray(r['positions'])-TL.SHIFT,
                pos_world=np.array(r['positions_world']),yaw0=0.,n_stops=5,design='DIV5',part=part,building=r['area']))
        return rooms
    assert part in ('train','val')
    rooms=[]
    for name,t in read(OUT/'audit_02.json').items():
        if t['part']!=part:continue
        r=TL.room_bank(name,'DIV5')
        for k in ['inc','pos_world','positions']:r[k]=r[k][t['keep']]
        r['out']=r['out'][:,t['keep']]
        rooms.append(r)
    return rooms

class Breathing(TL.Sim):
    def __init__(self,bank):
        super().__init__(bank)
        rigid,flex=segments()
        self.groups=[]
        for group in [rigid,flex[:1],flex[1:]]:
            b=copy(self.body)
            for k,z in zip(['P','N','A'],zip(*group)):
                setattr(b,k,torch.tensor(np.concatenate(z),device=self.dev,dtype=b.dt))
            self.groups.append(b)
        assert sum(len(b.P) for b in self.groups)==len(self.body.P)

    def clean(self,ri,q,yaw,delta):
        orig=self.body
        try:
            result=0
            for b,d in zip(self.groups,self.motions):
                self.body=b
                result=result+super().clean(ri,q,yaw,d)
            return result
        finally:self.body=orig

    def set_motion(self,rows,seed):
        m=[TL.MODES[int(k)] for k in rows[:,3]]
        def gen(s):return torch.Generator(device='cuda').manual_seed(s)
        def motion(k):return TL.L.motion(k,self.n,gen(seed),len(m),'cuda')
        moving=torch.tensor([k!='S' for k in m],device='cuda')[:,None,None]
        d=motion(m)-motion(['B']*len(m))*moving
        d=d*(.054/d.norm(dim=-1).amax(1).clamp_min(.054))[:,None,None]
        yaw=torch.tensor(rows[:,4],device='cuda')
        axis=torch.stack([-yaw.sin(),yaw.cos(),yaw*0],1)[:,None,:]
        f,ph,a,lag,scale=torch.rand((5,len(m),1,1),generator=gen(seed+3),device='cuda',dtype=torch.float64)
        phase=2*torch.pi*((.2+.2*f)*torch.arange(self.n,device='cuda')[None,:,None]/10+ph)
        br=axis*(.003+.003*a)*moving
        self.motions=[d,d+br*phase.sin(),d+br*(scale*.4+.5)*(phase+.3*lag).sin()]

    @torch.no_grad()
    def forward(self,rows,seed):
        self.set_motion(rows,seed)
        return super().simulate(rows,seed,['x'])['x']

def data(part,draws,seed,make,control=False,raw=None):
    rooms=rooms_for(part)
    b=TL.L.Bank(rooms,'cuda')
    rows=TL.schedule(b,rooms,draws,seed)
    sim=TL.Sim(b)
    if control:
        assert read(OUT/'body.json')['passed_relative']
        body=Breathing(b)
    variants=['x','off','swap'] if control else ['x']
    values={k:[] for k in variants}
    if control:values['b3']=[]
    for j in range(0,len(rows),24):
        samples=rows[j:j+24]
        v=sim.simulate(samples,seed+j,variants)
        if raw is not None:raw.append(v['x'])
        if control:v['b3']=body.forward(samples,seed+j)
        for key,x in v.items():values[key].append(make(x))
        if j%960==0:print(part,j,len(rows),flush=True)
    inputs={k:torch.cat(v,0) for k,v in values.items()}
    assert all(torch.isfinite(x).all() for x in inputs.values())
    views,shift=zip(*[center(r['maps'][-1],r['stops'][2,0]) for r in rooms])
    b.center=torch.tensor(np.stack(shift),device='cuda')
    b.view=torch.tensor(np.stack(views),device='cuda').float()
    return b,rows,inputs
