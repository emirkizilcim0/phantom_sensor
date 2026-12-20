"""Compare search heads on the same observations, without scene or truth inputs."""
from collections import deque
import numpy as np
import torch
from models.temporal_search import StoppedSearch
from models.mobile_locator import MobileLocator

class SearchCompare:
    def __init__(self,tx):
        self.tx=tx
        self.short=StoppedSearch('t10')
        self.temporal=StoppedSearch('temporal')
        self.mobile=MobileLocator(tx)
        self.dual=None
        self.dual_error=None
        self.use_dual=False
        self.clear()

    def clear(self):
        self.mobile.reset()
        self.scans=deque(maxlen=3)
        self.stops=deque(maxlen=3)
        self.begin_stop()

    def begin_stop(self):
        self.short.reset()
        self.temporal.reset()
        self.replacing=False
        self.outputs={}

    def select_dual(self,enabled):
        self.use_dual=enabled
        if enabled:self.split()

    @torch.inference_mode()
    def split(self):
        if len(self.scans)!=3 or 'mobile' not in self.outputs or 't26' in self.outputs:
            return
        if self.dual is None:
            from models.dual_funnel import DualFunnel
            if self.dual_error:return
            try:
                self.dual=DualFunnel()
            except (OSError,RuntimeError,KeyError) as exc:
                self.dual_error='T26 weights unavailable. Choose another model.'
                print(self.dual_error,exc,flush=True)
                return
        xy,heat,sectors=self.dual.predict(self.mobile,self.scans)
        r=self.outputs['mobile']
        self.outputs['t26']=dict(r,policy='t26',regions=np.asarray(r['origin'],float)+xy,heat=heat,sectors=sectors)

    @torch.inference_mode()
    def infer(self,t,robot,scan,raw,wifi,threshold,enabled):
        outputs={}
        for key,model in [('t10',self.short),('temporal',self.temporal)]:
            q=model.observe(scan,raw,self.tx-robot)
            outputs[key]=dict(regions=robot+q['centres'],heat=q['heat'],trust=q['trust'],
                              windows=q['windows'],value=q.get('activity',wifi),
                              threshold=q.get('threshold',threshold))
        # The live view refreshes at 2 Hz. Replace the current stop's sample,
        # retaining two earlier completed stops, never overlapping windows.
        if self.replacing:
            self.mobile.history.pop()
            self.stops.pop()
            self.scans.pop()
        if self.mobile.history and (t-self.mobile.history[-1][-1]<4. or t-self.mobile.history[-1][-1]>20.):
            self.mobile.reset()
            self.stops.clear()
            self.scans.clear()
        q=self.mobile.listen(t,robot,scan[0],raw)
        self.scans.append(torch.nn.functional.avg_pool2d(torch.as_tensor(scan[0],dtype=torch.float32),4))
        self.stops.append(robot.copy())
        self.replacing=True
        outputs['mobile']=dict(regions=q['regions'],heat=q['probabilities'],trust=q['last_gate'],
                               windows=q['listens'],value=wifi,threshold=threshold)
        for key,r in outputs.items():
            r.update(policy=key,origin=robot.copy(),head='fusion' if key=='temporal' else 'wifi',
                     wifi=wifi,fusion=r['value'],blocked=False,
                     alert=enabled and r['value']>=r['threshold'],ranked=True)
        self.outputs=outputs
        if self.use_dual:self.split()
