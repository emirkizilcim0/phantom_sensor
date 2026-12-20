"""Retrospective feasibility using known walker positions. Never used to make predictions."""
from pathlib import Path
import json,numpy as np
OUT=Path(__file__).resolve().parents[3]/'slam_out/v6_next/transfer_31'

def polar(x):
    return np.arctan2(x[:,1],x[:,0]),np.linalg.norm(x,axis=1)

def offset(a,b):return np.abs(np.angle(np.exp(1j*(a-b))))

def examine(part):
    with np.load(OUT/(part+'_predictions.npz')) as pred:d=dict(pred)
    a,w,lo,hi=d['keep_fs'].T
    budget=np.deg2rad(w)*(hi**2-lo**2)/2
    ang,r=polar(d['end'])
    anchor,r0=polar(d['xy'][d['keep_ids'][:,0]].astype(float))
    miss=(offset(a,ang)>np.deg2rad(w/2))|(r<lo)|(r>hi)
    possible=np.zeros(len(a),bool)
    for width in np.deg2rad(np.arange(30,151,15)):
        start=np.deg2rad(np.arange(0,360,5))
        mid=start+width/2
        angular=((offset(mid,ang[:,None])<=width/2+1.e-10)&
                 (offset(mid,anchor[:,None])<=width/2+1.e-10)).any(1)
        span=2*budget/width
        near=np.arange(0,6.76,.25).clip(np.sqrt(np.maximum(0,r0**2-span))[:,None],r0[:,None])
        radial=((near<=r[:,None]+1.e-8)&(r[:,None]**2<=near**2+span[:,None]+1.e-7)).any(1)
        possible|=angular&radial
    assert possible[~miss].all()
    far=offset(anchor,ang)>np.deg2rad(150)
    return dict(original_misses=int(miss.sum()),angular_separation_above_150=int((far&miss).sum()),
                impossible_retaining_point=int((miss&~possible).sum()),feasible_retaining_point=int((miss&possible).sum()))

if __name__=='__main__':
    result={p:examine(p) for p in ('val','test','matched') if (OUT/(p+'_predictions.npz')).exists()}
    print(result)
    (OUT/'constraint.json').write_text(json.dumps(result,indent=2))
