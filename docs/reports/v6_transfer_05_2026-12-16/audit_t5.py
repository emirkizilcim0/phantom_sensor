"""Recount frozen T5 predictions and characterize the terminal decision. No fitting or checkpoint selection."""
from pathlib import Path
import json
import numpy as np

P=Path(__file__).resolve().parents[3]/'slam_out/v6_next/transfer_05'
read=lambda file:json.loads((P/file).read_text())
rooms=read('rooms.json')
m=dict(np.load(P/'run/missions_test.npz'))
p=dict(np.load(P/'run/props_test.npz'))
z=dict(np.load(P/'test_decisions.npz'))
assert np.array_equal(p['names'],m['names'])
r=m['room']; a=np.arange(len(r)); left=m['kind']==1
y=np.array([np.array(rooms[m['names'][i]]['positions'])[q]-[2,0] for i,q in zip(r,m['q'])])
assert len(np.unique(r))==12 and len(r)==2864
regions=p['props'][r,-1]
d=np.linalg.norm(y[:,:,None]-regions[:,None],axis=3)
h=d<2
side=y[:,-1,1]>0
def rate(x):
    return float(np.mean([x[side].mean(),x[~side].mean()]))
def metric(c):
    return rate(h[a,-1,c])
c={k[7:]:v[:,-1] for k,v in z.items() if k.startswith('choice_')}
report=read('scores.json')['per_prefix']['k5']
for k,choice in c.items():
    assert abs(metric(choice)-report[k]['hit'])<1.e-6
    print(k, round(metric(choice)*100,4))
f=c['primary']
print('history corrupted',rate(z['history_corrupt_hit'][:,-1]),'shuffle',rate(z['shuffled_hit'][:,-1]))
print('modal room counts')
modal=np.zeros_like(f)
for i,name in enumerate(m['names']):
    ix=r==i
    v=np.bincount(f[ix],minlength=3)
    modal[ix]=v.argmax()
    print(name, v, 'net rescues',int((h[ix,-1][np.arange(ix.sum()),f[ix]].astype(int)-h[ix,-1][np.arange(ix.sum()),c['map'][ix]]).sum()))
print('room modal agreements',np.sum(f==modal),'modal score',metric(modal))
print('body off same',np.sum(f==c['off']),'donor same',np.sum(f==c['swap']))
ex=np.zeros(len(r))
pairs={k:[] for k in ['score_temporal','score_last','score_temporal_off','score_plant','primary_logits']}
for room in np.unique(r):
    grp={k:[] for k in pairs}
    for kind in range(2):
        for mode in range(4):
            ix=np.flatnonzero((r==room)&(m['kind']==kind)&(m['mode']==mode))
            ex[ix]=h[ix,-1][:,f[ix]].mean(1)
            j=ix[h[ix,-1].sum(1)==1]
            good=h[j,-1].argmax(1)
            u,v=np.where(good[:,None]<good[None])
            for k in pairs:
                B=z[k][j,-1,:3]
                diff=B[u,good[u]]-B[u,good[v]]+B[v,good[v]]-B[v,good[u]]
                grp[k].extend((diff>0)+.5*(diff==0))
    for k in pairs:
        if grp[k]:pairs[k].append(np.mean(grp[k]))
print('exact expected matched shuffle',rate(ex))
for k,w in pairs.items():
    boot=np.random.default_rng(27).choice(w,(4000,len(w))).mean(1)
    print(k,len(w),np.mean(w),np.percentile(boot,[2.5,97.5]))
print('walking subset n',int(left.sum()))
for j in [0,3]:
    dist=np.linalg.norm(y[left,-1]-y[left,j],axis=1)
    old=h[left,j]; end=h[left,-1]
    unique=(old.sum(1)==1)&(end.sum(1)==1)
    print(j+1,'to final, median net movement',np.median(dist),'over 2m',int((dist>2).sum()),
          'changed hit set',int((old!=end).any(1).sum()),'unique at both',int(unique.sum()),
          'different unique winner',int((unique&(old.argmax(1)!=end.argmax(1))).sum()))
print('none wins',int((z['primary_logits'][:,-1].argmax(1)==3).sum()))
print('median total walking length',np.median(m['path_len'][left].sum(1)))
# Post-hoc diagnostic: identical feature vector across every room, site and listen.
# Preserves timing, route, transmitter location and map. No fitting.
import torch,sys
sys.path.insert(0,str(P.parents[2]/'simulation/v6next'))
import t5_model as tm
torch.set_num_threads(2)
nets=tm.load_nets(read('selection.json')['tags']['temporal'])
trust=tm.Trust()
trust.load_state_dict(torch.load(P/'checkpoints/trust.pt',weights_only=True,map_location='cpu')['state'])
trust.eval()
with torch.inference_mode():
    for part in ['val','test']:
        d=tm.load(part)
        side=d['y'][:,-1,1]>0
        raw=d['natural']
        mean=np.broadcast_to(nets[0].mu.numpy(),raw.shape).copy()
        out=[]
        for xx in (raw,mean):
            ss=tm.score(nets,d,'natural','cpu',x=xx)
            logits,gain=trust(*[torch.tensor(t) for t in (xx,ss,d['prior'],d['t'])])
            choice=logits[:,-1,:3].argmax(1).numpy()
            out.append(choice)
            print(part,'raw' if xx is raw else 'mean',rate(d['hits'][np.arange(len(xx)),-1,choice].astype(float)))
        if part=='test':assert np.array_equal(out[0],f)
        print('agreement',np.mean(out[0]==out[1]))
