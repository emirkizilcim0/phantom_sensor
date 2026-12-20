"""Final-scan-only training. A common mask applies before the radio trust gate."""
from pathlib import Path
from unittest.mock import patch
import hashlib,json
import numpy as np
import torch
import torch.nn.functional as F
import t19_fit as m
from t19_fit import s,t
from t17_eval import load

OUT=m.OUT.parent/'transfer_22'
BASE=m.BASE.parent/'transfer_22'
def save(k,v):
    (OUT/k).write_text(json.dumps(v,indent=2,default=float,allow_nan=False))

def lock():
    m.verify()
    assert m.hashes()==t.w.read(m.OUT/'lock.json')
    root=Path(__file__).parents[2]
    paths=[Path(__file__).with_name('t22_'+k+'.py') for k in ('data','fit','eval')]
    paths+=[OUT/k for k in ('PLAN.md','weights.pt','val.json')]+[m.OUT/'lock.json',root/'slam/robot_rx_interactive.py']
    return {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

def records(i,part):
    home=OUT.parent/f'transfer_{i}'
    base=BASE.parent/f'transfer_{i}'
    for r in t.w.read(home/(part+'.json')):
        name=r['name']
        if i in (12,14):
            with np.load(base/(name+'_trip.npz')) as a,np.load(base/(name+'_radio.npz')) as x:
                assert x['clean'].shape==(5,8,400,52)
                yield r,a['poses'],a['tx'],a['ranges'][-1],a['paths'][:,-1],x['clean'],x['empty']
        else:
            assert i==22
            with np.load(base/'bend'/(name+'_trip.npz')) as a,np.load(base/'bend'/(name+'_radio.npz')) as x, np.load(base/'stay'/(name+'_radio.npz')) as y:
                assert np.array_equal(x['positions'],a['poses'])
                assert (y['positions']==a['poses'][-1]).all()
                assert np.array_equal(x['anchors'],y['anchors']) and x['anchors'][-1]==399
                assert np.array_equal(x['clean'][2],y['clean'][2]) and np.array_equal(x['empty'][2],y['empty'][2])
                values=[np.concatenate([x[k],y[k][:2]]) for k in ('clean','empty')]
                yield r,a['poses'],a['tx'],a['ranges'][-1],a['paths'][:,-1],*values

@torch.no_grad()
def data(splits):
    front=t.ev.t.tr.Front().eval()
    groups=[]
    for i,part in splits:
        for row,p,tx,ranges,endpoint,clean,empty in records(i,part):
            scan=torch.tensor(t.ev.t.tr.t.s.scan(ranges,row['name']+'2'))[None]
            base,valid=front.map_features(scan)
            # One final scan. No earlier maps, direction priors or layout-based gating.
            prior=base.new_full((3,576),-np.log(576))
            prior[2]=base[0]
            floor=torch.zeros_like(prior);floor[2]=valid[0]
            scans=scan.new_zeros(3,2,24,24)
            scans[2]=F.avg_pool2d(scan,4)[0]
            raw_noise=np.random.default_rng([row['seed'],0,121]).standard_normal((3,8,400,52),dtype=np.float32)
            raw=np.abs(clean+.02*empty.mean(-1)[:,:,None,None]*raw_noise[[0,1,2,0,1]])
            assert np.isfinite(raw).all()
            origins=torch.tensor(tx-p[[0,1,2,2,2]],dtype=torch.float32)
            radio,feat,_=front.radio_features(prior[[0,1,2,0,1]].repeat_interleave(8,0),
                   torch.tensor(raw).flatten(0,1),origins.repeat_interleave(8,0))
            for ids in ([0,1,2],[3,4,2]):
                def ordered(v):return v.reshape(5,8,-1)[ids].transpose(0,1)
                groups.append(dict(base=prior.expand(8,-1,-1),valid=floor.expand(8,-1,-1),
                    radio=ordered(radio),feat=ordered(feat),tx=origins[ids].expand(8,-1,-1),
                    times=torch.tensor([3.99,10.99,20.24]).expand(8,-1),scan=scans.expand(8,-1,-1,-1,-1),
                    target=torch.tensor(endpoint-p[2],dtype=torch.float32)))
    z={k:torch.cat([g[k] for g in groups]) for k in groups[0]}
    y=z.pop('target')
    for k,v in z.items():
        a,b=v.unflatten(0,(-1,2,8)).unbind(1)
        assert torch.equal(a[:,:,-1],b[:,:,-1]),k
        if k in ('base','valid','scan','times'):assert torch.equal(a,b),k
    assert not z['scan'][:,:2].any() and not z['valid'][:,:2].any() and z['base'][:,:2].unique().numel()==1
    assert torch.equal(*y.unflatten(0,(-1,2,8)).unbind(1))
    return z,y

def inputs(splits):
    z,y=data(splits)
    x=s.inputs(z)[0]
    print('masked pairs',splits,len(y)//2,flush=True)
    return x,y,torch.zeros_like(x[:,0])

if __name__=='__main__':
    torch.set_num_threads(3)
    assert not (OUT/'lock.json').exists()
    tr=inputs([(12,'train'),(14,'train')])
    val=inputs([(12,'val'),(14,'val'),(22,'val')])
    with patch.object(m,'SEEDS',(2201,2211,2221)):
        states=m.fit('unmatched',tr,val)
    torch.save(dict(unmatched=states),OUT/'weights.pt')
