"""Investigate only the center containment invariant. No targets or metrics."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'simulation/v6next'))
import t25_eval as e
import numpy as np
e.torch.set_num_threads(3)
def check(f,y):
    a,r=e.polar(y)
    print('maximum excess radians, near, far',np.max(e.diff(a,f[:,0])-np.deg2rad(f[:,1]/2)),np.max(f[:,2]-r),np.max(r-f[:,3]))
    return e.covered(f,y)
with e.patch.object(e.s,'OUT',e.OUT),e.patch.object(e.s,'BASE',e.BASE):
    z=e.s.blind(e.s.data('matched'))
x,ids,_=e.encode(e.tf.t19(z),e.registered(z['scan'],z['tx'][:,-1:]-z['tx']))
o=e.infer(x)
q,c=e.change(ids,e.outputs(x,ids,o),e.load_cfg()['policy'])
for f in e.funnels(x,o,q,e.reference(x,ids),e.load_cfg()['funnel']):
    y=e.XY[q[:,0].numpy()].astype(float)
    hit=check(f,y)
    print(f[~hit][:5],y[~hit][:5])
