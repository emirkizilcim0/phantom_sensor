"""Post-prediction error analysis. Ground truth is inaccessible to predictors."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'slam_out/v6_next/transfer_18'
BASE=Path('D:/kiroshi_cache/v6_next/transfer_18')
def read(file):return json.loads((OUT/file).read_text())

def main():
    raw=np.load(OUT/'test_predictions.npz')
    grid=np.stack(np.meshgrid(*[(np.arange(24,dtype=np.float32)-11.5)*.60]*2),-1).reshape(-1,2)
    y=raw['target']
    tx=[]
    for r in read('test.json'):
        with np.load(BASE/(r['name']+'_trip.npz')) as a:
            tx.extend([a['tx']-a['poses'][-1]]*8)
    tx=np.stack(tx)
    centers=grid[raw['T14_ids'][:,0]]
    error=np.linalg.norm(centers-y,axis=1)
    assert np.allclose(error,raw['T14_dist'][:,0])
    rng=np.random.default_rng(1855)
    ix=rng.integers(len(y)//8,size=(5000,len(y)//8))
    def interval(a):
        b=a.reshape(-1,8).mean(1)
        return [b.mean(),*np.percentile(b[ix].mean(1),[2.5,97.5]).tolist()]
    def angle(points):
        return np.abs(np.angle(np.exp(1j*(np.arctan2(points[:,1],points[:,0])-np.arctan2(y[:,1],y[:,0])))))
    def norm(x):return np.linalg.norm(x,axis=-1)
    def stats(points):
        return dict(hit=(norm(points-y)<2).astype(float),bearing45=(angle(points)<np.pi/4).astype(float),
                    rx_abs=np.abs(norm(points)-norm(y)),tx_abs=np.abs(norm(points-tx)-norm(y-tx)))
    # Every walk in a room has identical pose, scan and Tx inputs. Swap predictions across walks.
    baseline=stats(centers)
    swaps=[stats(np.roll(centers.reshape(-1,8,2),i,axis=1).reshape(-1,2)) for i in range(1,8)]
    report={'paired_within_room':{}}
    for k,v in baseline.items():
        other=np.mean([a[k] for a in swaps],0)
        report['paired_within_room'][k]=dict(matched=v.mean(),swapped=other.mean(),difference=interval(v-other))
    da=np.degrees(angle(centers))
    dr=np.abs(norm(centers)-norm(y))
    for k,mask in [('all',error>=0),('large',error>6),('first_hit',error<2)]:
        report[k]=dict(n=int(mask.sum()),angle_over90=int((da[mask]>90).sum()),median_angle=np.median(da[mask]),
            median_abs_range=np.median(dr[mask]),true_range=np.median(norm(y)[mask]),
            predicted_range=np.median(norm(centers)[mask]),range_within2=int((dr[mask]<2).sum()))
    a=raw['T14_dist'];b=raw['T18_dist']
    wrong=(error>6)
    opposite=wrong&(da>90)
    report['opposite']=dict(n=int(opposite.sum()),range_within2=int((opposite&(dr<2)).sum()),
        T14=int((opposite&(a.min(1)<2)).sum()),T18=int((opposite&(b.min(1)<2)).sum()))
    report['best_of_three_p90_change']=np.percentile(
        np.percentile(b.min(1).reshape(-1,8)[ix],90,axis=(1,2))-
        np.percentile(a.min(1).reshape(-1,8)[ix],90,axis=(1,2)),[2.5,97.5]).tolist()
    for j in (2,3):
        old=a[:,:j].min(1)<2
        new=b[:,:j].min(1)<2
        report[f'after{j}']=dict(gained=int((~old&new).sum()),lost=int((old&~new).sum()))
    report['map_constant']=bool((np.ptp(raw['map_ids'].reshape(-1,8,3),axis=1)==0).all())
    (OUT/'diagnostics.json').write_text(json.dumps(report,indent=2,default=float))
    print(report)
if __name__=='__main__':main()
