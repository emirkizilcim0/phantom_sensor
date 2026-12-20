"""Separate three-listen state, optional fresh radio and evaluation labels."""
import numpy as np
import torch,json,sys
from unittest.mock import patch
from pathlib import Path
import t29_fit as prev
from t26_fit import tf,t,dev,encode,registered,predict,s
from t26_sectors import area,covered,XY,A,R
from models.funnel import contains
from models.split_funnel import polar_features
from torch.nn import functional as F
OUT=prev.OUT.parent/'transfer_31'
BASE=prev.BASE.parent/'transfer_31'
def save(name,d):
    (OUT/name).write_text(json.dumps(d,indent=2,allow_nan=False,default=float))

def rows(part):
    return t.w.read((tf.OUT if part in ('train','val') else OUT)/(part+'.json'))

def observed(part):
    if part in ('train','val'):
        records=tf.load_split(part)
        z={k:torch.cat([a['z']['moving_causal'][k] for a in records]) for k in records[0]['z']['moving_causal']}
        ok=torch.stack([a['ok'] for a in records]).repeat_interleave(8,0)
    else:
        with patch.object(s,'BASE',BASE),patch.object(s,'OUT',OUT):
            obs=s.data(part)
        z=s.blind(obs);ok=obs['ok']
    assert not set(z)&{'ok','target','connected'}
    return z,ok.numpy()

def labels(part,ok):
    pts=[]
    for row in rows(part):
        with np.load(BASE/(row['name']+'_trip.npz')) as a:
            assert a['paths'].shape==(8,2425,2)
            pts.extend(a['paths'][:,[2024,2424]]-a['poses'][2])
    pt=np.array(pts)
    return dict(now=pt[:,0],end=pt[:,1],ok=ok)

@torch.no_grad()
def before(z,part):
    scan=registered(z['scan'],z['tx'][:,-1:]-z['tx'])
    x,ids,_=encode(tf.t19(z),scan)
    if part=='train':
        packs=[]
        for k in range(4):
            with np.load(prev.OUT/f'fold{k}.npz') as b:
                assert not set(b['train']//8)&set(b['index']//8)
                packs.append(dict(b))
        ix=np.concatenate([g['index'] for g in packs])
        assert np.array_equal(np.sort(ix),np.arange(len(x)))
        def get(k):return np.concatenate([g[k] for g in packs])[ix.argsort()]
        x[:,42:44]=torch.tensor(get('prob'))
        ids=torch.tensor(get('ids'));p=get('posterior')
    else:p=predict(x)
    fs=prev.sector(p,x,ids)
    assert covered(fs,XY[ids[:,0].numpy()].astype(float)).all()
    return dict(x=x,ids=ids.numpy(),p=p,fs=fs)

@torch.no_grad()
def extra(part,z,idx=None):
    # Only one window at the same receiver pose. No new map or scan.
    batch=[]
    if idx is None:idx=np.arange(len(z['base']))
    assert len(idx) and (np.diff(idx)>0).all()
    for j,row in enumerate(rows(part)):
        local=idx[idx//8==j]%8
        if not len(local):continue
        with np.load(BASE/(row['name']+'_radio.npz')) as a:
            assert np.array_equal(a['last'][-1],np.arange(8)*2425+2424)
            noise=np.random.default_rng([row['seed'],31,4]).standard_normal((8,400,52),dtype=np.float32)
            amp=np.abs(a['clean'][-1,local]+.02*a['empty'][-1,local].mean(-1)[:,None,None]*noise[local])
            batch.append(amp)
    raw=torch.tensor(np.concatenate(batch))
    assert torch.isfinite(raw).all()
    u,f,_=tf.stack()['front'].radio_features(z['base'][idx,2],raw,z['tx'][idx,2])
    return u,f

@torch.no_grad()
def updated(z,new,idx):
    # A rolling front-end replaces the last window with a later one. T31 sees both.
    later={k:v[idx].clone() for k,v in z.items()}
    later['radio'][:,2]=new[0][idx];later['feat'][:,2]=new[1][idx]
    later['times'][:,2]+=4
    assert torch.equal(later['scan'],z['scan'][idx])
    raw=tf.t19(later)
    return torch.cat([raw['x36'].half().float(),raw['raw19'].half().float().transpose(0,1)/4],1)

def inside(fs,pts):
    return np.array([contains(dict(zip(('direction','width_deg','near','far'),a)),np.zeros(2),p)
                     for a,p in zip(fs,pts)])

def mass_mask(fs):
    # Exact fractional area of polar bins inside an arbitrary sector.
    a,w,lo,hi=np.moveaxis(fs,1,0)
    center=(np.arange(A)+.5)*2*np.pi/A
    r=np.arange(R)*.5
    offset=np.abs(np.angle(np.exp(1j*(center-a[:,None]))))
    angle=np.clip((np.deg2rad(w[:,None]/2)-offset)*A/(2*np.pi)+.5,0,1)
    radial=(np.minimum((r+.5)**2,hi[:,None]**2)-np.maximum(r**2,lo[:,None]**2)).clip(min=0)/(r+.25)
    return radial[:,:,None]*angle[:,None,:]

def dev_cache(part,phase):
    assert part in ('train','val')
    dest=OUT/f'{part}_{phase}.pt'
    if dest.exists():return torch.load(dest,weights_only=False,map_location='cpu')
    z,ok=observed(part)
    if phase=='pre':data=before(z,part)
    elif phase=='post':data=updated(z,extra(part,z),torch.arange(len(ok)))
    elif phase=='labels':data=labels(part,ok)
    else:raise ValueError(phase)
    torch.save(data,dest)
    return data

if __name__=='__main__':
    torch.set_num_threads(3)
    for part in ('train','val'):
        for phase in sys.argv[1:]:
            data=dev_cache(part,phase)
            print(part,phase,len(data) if torch.is_tensor(data) else data.keys(),flush=True)
