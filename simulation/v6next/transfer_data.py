"""Natural CSI from three ordered stops, with a robot-defined frame and independent draws."""
import json
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from transfer_plan import OUT, PARTS, META, NEW, CACHE, STOPS, EXTRA, VAL, FRESH
import gpub_lib as L
from familiar_data import ThreeStops, MODES, dyn

MAN = json.loads((OUT/'split.json').read_text())
assert MAN['parts']==PARTS


def room(rn,part):
    assert rn in PARTS[part]
    rec = MAN['rooms'][rn]
    rot = np.array(rec['rotation'])
    storage = NEW if rn in EXTRA+VAL+FRESH else CACHE
    n = rec['n']
    def load(kind,s):
        with np.load(storage/f'{kind}_{rn}_{s}.npz') as f:
            info=json.loads(str(f['meta']))
            assert info['room']==rn and info['stop']==s and info['kind']==kind
            return dict(f)
    t=load('T','c')
    inc=np.stack([L._rows(t['inc/'+str(q)]) for q in range(n)])
    out,empty=[],[]
    for s in STOPS:
        a=load('S',s)
        e=t if s=='c' else load('E',s)
        assert np.allclose(a['src'],e['rx'],atol=1e-6)
        out.append(np.stack([L._rows(a['out/'+str(q)]) for q in range(n)]))
        empty.append(L.D.empty_cfr(e['txrx']))
    with np.load(CACHE/f'room_{rn}.npz') as f:
        maps=f['maps'][:3]
        # Inverse map of new pixel centres to old array indices. Handles sub-pixel rotations.
        ys,xs=np.mgrid[:96,:96]
        uv=(np.stack([xs,ys],-1)-47.5)@rot.T
        col,row=np.rint(uv+47.5).astype(int).transpose(2,0,1)
        assert np.array_equal(col,xs) and np.array_equal(row,ys if rec['sign']==1 else 95-ys)
        maps=maps[:,:,row,col]
        assert np.all(maps.sum(1)==1)
        xy=f['positions']@rot
        assert int((xy[rec['keep'],1]>0).sum())==rec['left']
        return dict(room=rn,part=part,building=rec['area'],n_stops=3,design='A',yaw0=0.,
                    pos_world=np.asarray(META[rn]['positions_world'][:n]),positions=xy,inc=inc,
                    out=np.stack(out),empty=np.stack(empty),maps=maps,stops=f['stops'][:3]@rot,
                    tx=f['tx']@rot,t_end=f['t_end'][:3],windows=f['windows'][:3])


def schedule(rooms,part):
    seed={'train':1037,'val':2043,'fresh':3059,'repeat':4087}[part]
    rng=np.random.default_rng(seed)
    rows=[]
    for i,r in enumerate(rooms):
        ids=np.array(MAN['rooms'][r['room']]['keep'])
        p=r['positions'][ids]
        d=np.linalg.norm(p[None]-p[:,None],axis=-1)
        for j in range(24 if part=='train' else 9):
            _,donor=linear_sum_assignment(rng.random(d.shape)+1000*(d<1.))
            assert np.min(d[np.arange(len(ids)),donor])>=1.
            for k,q in enumerate(ids):
                rows.append([i,q,ids[donor[k]],j%3,rng.uniform(0,2*np.pi),rng.uniform(15,30)])
    rng.shuffle(rows)
    return np.array(rows),seed


class Simulation(ThreeStops):
    @torch.no_grad()
    def simulate(self,rows,seed,part):
        t=torch.as_tensor(rows,device=self.dev)
        ri,q,donor=t[:,:3].long().T
        gen=lambda s: torch.Generator(device=self.dev).manual_seed(s)
        delta=L.motion([MODES[int(k)] for k in rows[:,3]],self.n,gen(seed),len(rows),self.dev)
        peak=delta.norm(dim=-1).amax(1)
        delta=delta*(.06/peak.clamp_min(.06))[:,None,None]
        assert delta.norm(dim=-1).max()<=.0600001
        h0=self.bank.empty[ri,:3,None].expand(-1,-1,1000,-1)
        def receive(body):
            x=L.impair((h0+body).flatten(0,1),gen(seed+1),t[:,5].repeat_interleave(3))
            return dyn(x.reshape(len(rows),3,250,4,52).mean(3)).half()
        y=self.clean(ri,q,t[:,4],delta)
        result={'x':receive(y)}
        if part=='train':
            # Randomize the physical response before receiver processing. Labels stay unchanged.
            gain=10**((torch.rand(len(rows),device=self.dev,generator=gen(seed+2))*12-6)/20)
            result['aug']=receive(y*gain[:,None,None,None])
        if part in ['fresh','repeat']:
            result['swap']=receive(self.clean(ri,donor,t[:,4],delta))
            result['off']=receive(0.)
        return result


def dataset(part,budget):
    rooms=[room(n,part) for n in PARTS[part]]
    rows,seed=schedule(rooms,part)
    b=L.Bank(rooms,'cuda')
    sim=Simulation(b,'cuda')
    result={}
    for i in range(0,len(rows),24):
        if i%240==0:
            budget.check(12)
        v=sim.simulate(rows[i:i+24],seed*100000+i*4,part)
        for k,x in v.items():
            if k not in result:
                result[k]=x.new_empty(len(rows),*x.shape[1:])
            result[k][i:i+24]=x
    assert all(torch.isfinite(x).all() for x in result.values())
    ri,q,donor=torch.tensor(rows[:,:3].T,dtype=torch.long,device='cuda')
    result.update(ri=ri,target=b.pos[ri,q],alt=b.pos[ri,donor],rows=rows,
                  maps=b.maps[:,2].float(),poses=torch.cat([b.stops[:,:3],b.tx[:,None]],1))
    print('simulated',part,len(rows),'remaining',round(budget.left()),flush=True)
    return result


if __name__=='__main__':
    for part,names in PARTS.items():
        banks=[room(n,part) for n in names]
        rows,_=schedule(banks,part)
        print(part,len(rows))
