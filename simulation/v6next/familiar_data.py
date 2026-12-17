"""Paired simulation for the frozen familiar-room diagnostic. No training or GPU work on import."""
import hashlib
import json
import math
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from familiar_plan import OUT, BASE, CACHE
import gpub_lib as L
from e20_lab import dyn

SPLIT = json.loads((OUT/'split.json').read_text())
NAMES = list(SPLIT)
MODES = ['B', 'BS', 'L']
REPEATS = dict(train=24, val=12, l1=6, l2=12)


def rooms():
    assert NAMES == json.loads((BASE/'gpub/runs_done.json').read_text())['info']['train_rooms']
    result = []
    for name, s in SPLIT.items():
        keys = s['train'] + s['val'] + s['test']
        assert len(keys) == len(set(keys)) and not set(keys).intersection(s['visible'] + s['blocked'])
        bank = L.build_bank(name)
        assert bank is not None and bank['part'] == 'train'
        with np.load(CACHE/f'room_{name}.npz') as src:
            assert list(src['stop_names'][:3]) == ['s1','c','s3']
        assert np.all(np.abs(bank['positions'][keys]) + .06 < 7.2)
        result.append(bank)
    return result


def schedule(data, part):
    seed = {'train':530, 'val':632, 'l1':734, 'l2':836}[part]
    rng, rot, noise, perm = [np.random.default_rng([seed, i]) for i in range(4)]
    rows = []
    for i, n in enumerate(NAMES):
        which = {'l1':'train','l2':'test'}.get(part, part)
        ids = np.array(SPLIT[n][which])
        xy = data[i]['positions'][ids]
        d = np.linalg.norm(xy[:,None]-xy,axis=-1)
        for rep in range(REPEATS[part]):
            # A derangement within this room and motion type. No train/test mixing.
            donor = np.arange(len(ids))
            if part in ('l1','l2'):
                _, donor = linear_sum_assignment(perm.random(d.shape) + 1000*(d<1))
                assert np.all(d[np.arange(len(ids)),donor] >= 1.)
            for j, q in enumerate(ids):
                rows.append((i,q,ids[donor[j]],rep%3,rot.uniform(0,2*np.pi),noise.uniform(15,30)))
    rng.shuffle(rows)
    return np.asarray(rows), seed


def preflight():
    data = rooms()
    stats = {}
    for part in REPEATS:
        rows, _ = schedule(data, part)
        counts = np.bincount(rows[:,3].astype(int))
        assert counts.min() == counts.max()
        stats[part] = dict(n=len(rows), per_motion=counts.tolist(), digest=hashlib.sha256(rows.tobytes()).hexdigest())
    return data, stats


class ThreeStops:
    """GPU-B simulator with explicit three-stop prefix and position-independent motion bound."""
    def __init__(self, bank, dev):
        self.bank, self.dev = bank, dev
        self.body = L.Body(dev)
        self.freq = torch.as_tensor(L.D.F_ABS, device=dev)
        self.n = int(bank.win[:,:3,1].max().item())//10 + 3

    def clean(self, ri, q, yaw, delta):
        b = self.bank
        ref = torch.cat((b.posw[ri,q], torch.full((len(q),1),1.10,device=self.dev,dtype=torch.float64)),1)
        inc = b.inc[ri,q]
        def coefficient(a):
            return ((a[...,0]+1j*a[...,1])[...,None] *
                    torch.exp(-2j*math.pi*self.freq*a[...,2:3])).to(torch.complex64)
        ci = coefficient(inc)
        parts = []
        for s in range(3):
            out = b.out[ri,s,q]
            ki, kj = inc[...,3:6], -out[...,3:6]
            mat = self.body.S(ki,kj,inc[...,2]*L.D.C0,out[...,2]*L.D.C0,ref,yaw).to(torch.complex64)
            # Preserve fractional start when the travel time is not a multiple of 100 ms.
            start = b.win[ri,s,0]
            steps = start[:,None]//10 + torch.arange(102,device=self.dev)
            dl = delta.gather(1,steps[...,None].expand(-1,-1,3)).float()
            a = torch.exp(-1j*self.body.K*torch.bmm(dl,ki.float().transpose(1,2)))
            v = torch.exp(1j*self.body.K*torch.bmm(dl,kj.float().transpose(1,2)))
            # Three-way products are evaluated in two stages to bound peak memory.
            term = torch.einsum('bij,btj,bjf->btif',mat,v,coefficient(out))
            wave = torch.einsum('bti,bif,btif->btf',a,ci,term)
            tick = (start%10)[:,None]+torch.arange(1000,device=self.dev)
            base = (tick//10)[...,None].expand(-1,-1,52)
            parts.append(torch.lerp(wave.gather(1,base),wave.gather(1,base+1),
                                    ((tick%10)/10.)[...,None].to(wave.dtype)))
        return torch.stack(parts,1)

    @torch.no_grad()
    def batch(self, rows, seed, swap):
        t = torch.as_tensor(rows, device=self.dev)
        ri,q,donor = t[:,:3].long().T
        gen = lambda s: torch.Generator(device=self.dev).manual_seed(s)
        delta = L.motion([MODES[int(k)] for k in rows[:,3]],self.n,gen(seed),len(rows),self.dev)
        peak = delta.norm(dim=-1).amax(1)
        delta = delta * (.06/peak.clamp_min(.06))[:,None,None]
        assert delta.norm(dim=-1).max() <= .0600001
        bg = self.bank.empty[ri,:3]
        def receive(h):
            amp = L.impair(h.flatten(0,1),gen(seed+1),t[:,5].repeat_interleave(3))
            return dyn(amp.reshape(len(rows),3,250,4,52).mean(3)).float()
        h0 = bg[:,:,None].expand(-1,-1,1000,-1)
        y = self.clean(ri,q,t[:,4],delta)
        data = dict(x=receive(h0+y), off=receive(h0), peak=peak)
        if swap:
            data['swap'] = receive(h0+self.clean(ri,donor,t[:,4],delta))
        return data

    def generate(self,data,part,budget):
        rows, seed = schedule(data,part)
        batches = []
        for i in range(0,len(rows),24):
            budget.check(4)
            batches.append(self.batch(rows[i:i+24],seed*100000+i*2,part in ('l1','l2')))
            if i%960==0:
                print(part, i, '/', len(rows), 'remaining seconds',round(budget.left()),flush=True)
        out = {k:torch.cat([z[k] for z in batches]) for k in batches[0]}
        r = torch.as_tensor(rows,device=self.dev)
        ri,q,donor = r[:,:3].long().T
        for k,z in out.items():
            assert torch.isfinite(z).all(), k
        out.update(ri=ri,q=q,donor=donor,rows=r,tgt=self.bank.pos[ri,q],alt=self.bank.pos[ri,donor])
        return out
