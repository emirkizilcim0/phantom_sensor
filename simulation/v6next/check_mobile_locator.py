"""Check CPU streaming inference against offline predictions for an entire walk per layout."""
import sys
import torch
import numpy as np
from t12_data import w,BASE,OUT,START
from models.mobile_locator import MobileLocator
from models.walk_search import XY
from t9_search import scan

def check(part):
    torch.set_num_threads(2)
    rows=w.read(OUT/f'{part}.json')
    saved=np.load(OUT/f'{part}_predictions.npz')
    maximum=0.
    # Translate both the robot and Tx to a different origin to test frame invariance.
    origin=np.array([93.5,-71.3])
    for i,row in enumerate(rows):
        name=row['name']
        z=np.load(BASE/f'{name}_trip.npz')
        a=np.load(BASE/f'{name}_radio.npz')
        gen=np.random.default_rng([row['seed'],0,121])
        amp=np.abs(a['clean']+.02*a['empty'].mean(-1)[:,:,None,None]*gen.standard_normal(a['clean'].shape,dtype=np.float32))
        j=i%8
        net=MobileLocator(z['tx']+origin)
        for k,p in enumerate(z['poses']):
            output=net.listen(10000+(START[k]+399)/100.,p+origin,scan(z['ranges'][k],name+str(k)),amp[k,j])
            assert output['listens']==k+1 and np.isclose(output['probabilities'].sum(),1.)
        target=i*8+j
        assert np.allclose(output['regions']-output['origin'],XY[saved['mobile'][target]],atol=1.e-5)
        maximum=max(maximum,np.max(abs(output['probabilities']-saved['heat'][target])))
        net.reset()
        assert not net.history
    assert maximum<1e-5
    print(part,len(rows),'streaming replays matched, maximum difference',maximum)
if __name__=='__main__':check(sys.argv[1])
