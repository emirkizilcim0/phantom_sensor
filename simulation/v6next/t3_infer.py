"""CPU-only inference on a final online map, after a separate presence decision.
96x96 grid at .15 m in route coordinates with x minimum -5.2, y minimum -7.2.
Channels occupied, free. Unknown cells have zeros in both. x forward, y left, origin first stop.
Use actual centre-stop x in metres. No simulator room or target data required.
"""
import numpy as np
import torch
from t3_search import center,load_maps,sequence,logit
from t3_risk import load_risk

class Searcher:
    def __init__(self,reduce_tail=False):
        self.models=load_maps('cpu')
        self.risk=load_risk() if reduce_tail else None

    @torch.inference_mode()
    def __call__(self,grid,center_stop_x):
        a=np.asarray(grid)
        if a.shape!=(2,96,96) or not np.isin(a,[0,1]).all() or np.any(a[0]*a[1]):
            raise ValueError('Expected separate binary occupied and free layers')
        if not 0< center_stop_x <=4:raise ValueError('Invalid middle stop in route coordinates')
        m,delta=center(a,center_stop_x-2.)
        u=torch.as_tensor(m,dtype=torch.float32)[None]
        base=logit(self.models,u)
        if not self.risk:
            xy=sequence(self.models,base)
        else:
            idx=logit(self.risk,u).argmax(1,keepdim=True)
            picks=[idx]
            selected=torch.zeros_like(base).scatter(1,idx,1.)
            for _ in range(2):
                scores=base+torch.stack([n.adjust(selected) for n in self.models]).mean(0)
                j=scores.masked_fill(selected.bool(),-torch.inf).argmax(1,keepdim=True)
                picks.append(j)
                selected=selected.scatter(1,j,1.)
            xy=self.models[0].xy[torch.cat(picks,1)]
        return xy[0].numpy()+delta+np.array([2.,0.])
