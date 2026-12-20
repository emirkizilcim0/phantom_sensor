"""Recover 15 cm supervision for the exact T24 training views. No test maps."""
from multiprocessing import Pool
import t24_views as v
import numpy as np
BASE=v.BASE.parent/'transfer_28'
axis=(np.arange(96)-47.5)*.15
grid=np.stack(np.meshgrid(axis,axis),-1)
old_truth=v.truth
def labels(origin,res,clear,end):
    x,y=np.floor((grid+end-origin)/res).astype(int).transpose(2,0,1)
    h,w=clear.shape
    ok=(x>=0)&(x<w)&(y>=0)&(y<h)
    ok[ok]=clear[y[ok],x[ok]]>.30
    return ok

def worker(row):
    v.truth=labels
    return v.views(row)

if __name__=='__main__':
    rows=v.w.read(v.g.OUT/'train.json')
    with Pool(2) as pool:groups=pool.map(worker,rows)
    a,b,c=map(np.stack,zip(*(item for group in groups for item in group)))
    with np.load(v.BASE/'views.npz') as previous:
        assert np.array_equal(a,previous['ranges']) and np.array_equal(b,previous['pose'])
    dst=BASE/'micro.npz'
    assert not dst.exists()
    v.g.d.d.save(dst,clear=c)
    print('Verified',c.shape)
