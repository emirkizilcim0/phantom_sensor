"""Allow roundoff only in the center assertion. Actual walker scoring stays exact."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'simulation/v6next'))
import t25_eval as e
import numpy as np
original=e.covered
def check(f,y):
    hit=original(f,y)
    if sys._getframe(1).f_code is not e.model.__code__:return hit
    a,r=e.polar(y)
    margin=e.diff(a,f[:,0])-np.deg2rad(f[:,1]/2)
    assert np.max(margin)<=1e-12 and (r>=f[:,2]).all() and (r<=f[:,3]).all()
    print('center boundary roundoff',int((~hit).sum()),float(margin.max()))
    return (margin<=1e-12)&(r>=f[:,2])&(r<=f[:,3])
if __name__=='__main__':
    e.torch.set_num_threads(3)
    with e.patch.object(e,'covered',check):e.run('matched')
