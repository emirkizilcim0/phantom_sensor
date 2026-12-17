"""Additional ground-truth floor and clearance labels for the same training images."""
import numpy as np
from multiprocessing import Pool
from t4_rooms import OUT,PREV
from t3_augment import pb,view

def job(i):
    seed=523000+i
    m,_=pb.build(seed,v2=(i%5==0))
    rng=np.random.default_rng(seed+5200)
    rows=[]
    for j in range(10):
        r=view(m,rng,with_floor=True)
        if r is not None:rows.append(r)
        if len(rows)==6:break
    return rows

if __name__=='__main__':
    with Pool(3) as pool:
        rows=[r for batch in pool.imap(job,range(256)) for r in batch]
    x,y,g=map(np.stack,zip(*rows))
    old=np.load(PREV/'scenes.npz')
    assert np.array_equal(x,old['maps']) and np.array_equal(y,old['labels'],equal_nan=True)
    print(x.shape,g.shape,g.mean((0,2,3)))
    with (OUT/'floors.npz').open('xb') as f:np.savez_compressed(f,labels=g)
