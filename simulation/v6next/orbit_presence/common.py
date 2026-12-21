from pathlib import Path
import sys, json, hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'slam'),str(HERE.parent),str(ROOT/'simulation/robot_testing')]
HOME=ROOT/'slam_out/v6_next'
OUT=HOME/'orbit_presence_01'
CACHE=Path('D:/kiroshi_cache/v6_next/transfer_23')
V4=ROOT/'slam_out/csi_presence_free_v4.pt'
def read(f):return json.loads(f.read_text(encoding='utf8'))
def save(f,obj):
    with f.open('x',encoding='utf8') as file:json.dump(obj,file,indent=2)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def hashes():
    files=[V4,HOME/'transfer_06/listen.pt',HOME/'transfer_06/interference.pt',HOME/'transfer_11/encoder.pt',
           HOME/'transfer_11/decode.pt',HOME/'transfer_12/models.pt',ROOT/'slam/robot_rx_pygame.py',
           ROOT/'slam/robot_rx_interactive.py',ROOT/'slam/walk_assist.py',ROOT/'models/mobile_search.py',
           ROOT/'simulation/robot_testing/e15_lab.py',HERE/'PLAN.md',HERE/'train.py',HERE/'common.py',
           HOME/'transfer_23/train.json', HOME/'transfer_23/val.json']
    return {str(p.relative_to(ROOT)):sha(p) for p in files}
def get(part):
    dev=part!='test'
    rows=read((HOME/'transfer_23' if dev else OUT)/(part+'.json'))
    base=CACHE if dev else OUT/'data'
    pairs=[]
    for r in rows:
        with np.load(base/(r['name']+'_radio.npz')) as x:
            a,b=x['clean'][:3],x['empty'][:3]
            assert a.shape==(3,8,400,52) and b.shape==(3,8,52)
            assert np.isfinite(a).all() and np.isfinite(b).all() and (b.mean(-1)>0).all()
            pairs.append((a.transpose(1,0,2,3),b.transpose(1,0,2)))
    return tuple(np.concatenate(i).astype('f') for i in zip(*pairs))
def draw(pair,seed,noise=.02):
    a,b=pair
    rng=np.random.default_rng(seed)
    eps=rng.standard_normal((2,*a.shape),dtype=np.float32)*(noise*b.mean(-1)[:,:,None,None])
    return np.abs(np.stack([a,np.broadcast_to(b[:,:,None],a.shape)])+eps)
def labels(n):return np.repeat([1,0],n)
def cutoff(s):
    neg=np.sort(s[1].ravel())[::-1]
    return max(0.,float(np.nextafter(float(neg[int(len(neg)*.05)]),np.inf)))
def modes(scores):
    for name,v in scores.items():
        if v.ndim==3:
            yield 'Stop',name,v
            yield 'Trip',name,v.max(-1)
        else:yield 'Trip',name,v
def baselines(raw):
    import torch
    from models import walk_sensing as ws
    from models.csi_presence_free import ReferenceFreeCSI
    v=ReferenceFreeCSI(V4)
    x=raw.reshape(-1,400,52)
    p=v.batch(x)[0]
    assert abs(float(p[0])-v(x[0])[0])<.0001
    load=lambda f:torch.load(ws.HOME/f,map_location='cpu',weights_only=True)
    w,g=load('listen.pt'),load('interference.pt')
    assert w['assist']
    feat=ws.describe(x)
    radio=ws.score(ws.load_heads(w['wifi']),np.concatenate([feat]*3,axis=-1))
    veto=ws.score(ws.load_heads(g['models']),ws.spectrum(x))>=g['threshold']
    radio[veto]=-1
    shape=raw.shape[:3]
    return {'v4':p.reshape(shape),'Orbit':radio.reshape(shape)}, {'v4':float(v.threshold),'Orbit':float(w['threshold'])}
