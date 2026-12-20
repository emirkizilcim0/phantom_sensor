"""Exploratory analysis of received range and transmitter-range asymmetry."""
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'slam_out/v6_next/transfer_19'
BASE=Path('D:/kiroshi_cache/v6_next/transfer_19')
def main():
    data=np.load(OUT/'test_predictions.npz')
    report=json.loads((OUT/'test_report.json').read_text())
    y=data['target']
    tx=[]
    for r in json.loads((OUT/'test.json').read_text()):
        with np.load(BASE/(r['name']+'_trip.npz')) as a:
            tx.extend([a['tx']-a['poses'][-1]]*8)
    tx=np.stack(tx)
    angle=np.arctan2(y[:,1],y[:,0])
    ids=(np.floor(angle*8/np.pi+.5).astype(int)%16)
    i,j=np.triu_indices(8,1)
    a,b=[(np.arange(0,len(y),8)[:,None]+k).flatten() for k in (i,j)]
    r=np.linalg.norm(y,axis=1)
    rt=np.linalg.norm(y-tx,axis=1)
    sel=(abs(r[a]-r[b])<=.5)&(abs(np.angle(np.exp(1j*(angle[a]-angle[b]))))>=np.pi/2)
    a,b=a[sel],b[sel]
    assert len(a)==report['pairs']['n']
    scores=data['raw_T19'][0]
    gain=scores[a,ids[a]]+scores[b,ids[b]]-scores[b,ids[a]]-scores[a,ids[b]]
    hit=.5+.5*np.sign(gain)
    assert np.isclose(hit.mean(),report['pairs']['T19'][0])
    gap=abs(rt[a]-rt[b])
    stats={}
    # Privileged component swaps solely for diagnosing the source of error.
    for key,theta,radius in [('axis',data['T19_bearing'],data['T19_distance']),
                              ('joint',None,None)]:
        if key=='joint':
            grid=np.stack(np.meshgrid(*[(np.arange(24)-11.5)*.6]*2),-1).reshape(-1,2)
            pts=grid[data['T19_ids'][:,0]]
            theta=np.arctan2(pts[:,1],pts[:,0])
            radius=np.linalg.norm(pts,axis=1)
        for label,ang,rng in [('measured',theta,radius),('true_range',theta,r),('true_angle',angle,radius)]:
            xy=rng[:,None]*np.stack([np.cos(ang),np.sin(ang)],1)
            dist=np.linalg.norm(xy-y,axis=1)
            stats[key+'_'+label]=dict(median=float(np.median(dist)),within2=int((dist<2).sum()),large=int((dist>6).sum()))
    for k,mask in [('both_matched',gap<=.5),('tx_gap_above_half',gap>.5),('tx_gap_above_two',gap>2)]:
        stats[k]=dict(n=int(mask.sum()),buildings=len(np.unique(a[mask]//8)),
                      hit=float(hit[mask].mean()) if mask.any() else None)
    for name in ('T14','T19'):
        xy=np.stack(np.meshgrid(*[(np.arange(24)-11.5)*.6]*2),-1).reshape(-1,2)
        points=xy[data[name+'_ids'][:,0]]
        bearing=np.arctan2(points[:,1],points[:,0])
        opposite=abs(np.angle(np.exp(1j*(angle-bearing))))>np.pi/2
        severe=data[name+'_dist'][:,0]>6
        stats[name]=dict(large=int(severe.sum()),large_opposite=int((severe&opposite).sum()),
                         large_range_close=int((severe&(abs(np.linalg.norm(points,axis=1)-r)<2)).sum()))
    (OUT/'diagnostics.json').write_text(json.dumps(stats,indent=2))
    print(stats)
if __name__=='__main__':main()
