"""Exploratory motion and centre-validity intervals, using the saved decisions only."""
from pathlib import Path
import json
import numpy as np

root=Path(__file__).resolve().parents[2]/'slam_out/v6_next/transfer_04'
d=dict(np.load(root/'new.npz'))
q=dict(np.load(root/'decisions.npz'))
rows=d['rows'];j=rows[:,0].astype(int);a=np.arange(len(j))
y=d['y'];hit=np.linalg.norm(d['proposals'][j]-y[:,None],axis=2)<2.
good=q['geometry'][:,1,:,2]
natural=hit[a,q['natural']]
base=hit[:,0]
prior=np.linalg.norm(d['old'][j]-y[:,None],axis=2)<2.
weights=np.random.default_rng(108117).multinomial(28,[1/28]*28,4000)
def summary(r,delta):
    acc=[]
    for left in (True,False):
        g=r&((y[:,1]>0)==left)
        den=np.bincount(j[g],minlength=28)
        num=np.bincount(j[g],weights=delta[g],minlength=28)
        acc.append(np.r_[num.sum()/den.sum(),(weights@num)/(weights@den)])
    z=np.mean(acc,axis=0)
    return [float(z[0]),*np.percentile(z[1:],[2.5,97.5]).tolist()]
out={}
all_trials=np.ones(len(a),bool)
for i,n in enumerate(['B','BS','L','S','active','all']):
    r=rows[:,3]==i if i<4 else (rows[:,3]!=3 if i==4 else all_trials)
    out[n]=summary(r,natural.astype(float)-base)
for column,name in [(0,'floor'),(1,'clear'),(2,'clear_hidden')]:
    old=(prior&q['geometry'][j,0,:,column]).any(1)
    new=(hit&q['geometry'][j,1,:,column]).any(1)
    out[name]=dict(old=summary(all_trials,old),new=summary(all_trials,new),gain=summary(all_trials,new.astype(float)-old))
out['first_clear_hidden_gain']=summary(all_trials,(natural&good[j,q['natural']]).astype(float)-(base&good[j,0]))
print(out)
with (root/'motion_intervals.json').open('x') as f:json.dump(out,f,indent=2)
