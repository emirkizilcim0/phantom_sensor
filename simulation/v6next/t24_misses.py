"""Post-test attribution of the remaining first-choice errors. No changes to picks."""
import numpy as np
from t24_views import OUT,XY
import json

def diagnose(part):
    with np.load(OUT/(part+'_predictions.npz')) as d:
        pick=d['T24_ids']
        err=np.linalg.norm(XY[pick]-d['target'][:,None],axis=-1)
        idx=np.arange(len(pick))
        inside,clear=d['labels'][idx,:,pick[:,0]].T
        bad=err[:,0]>6
        best=err.min(1)
        p=d['scan'][idx,0,pick[:,0]]
        def count(x):return int(np.count_nonzero(bad & x))
        groups={'outside':~inside,'inside_blocked':inside & ~clear,'clear':clear}
        assert sum(count(m) for m in groups.values())==bad.sum()
        return dict(over6=int(bad.sum()),causes={k:count(m) for k,m in groups.items()},
                    alternatives_within2=count(best<2),alternatives_within6=count(best<=6),
                    high_inside_score=count(p>=.6),no_valid_candidate=count(~d['labels'][idx[:,None],1,pick].any(1)),
                    buildings_at_least_one=int(bad.reshape(-1,8).any(1).sum()))
if __name__=='__main__':
    result={part:diagnose(part) for part in ('test','matched')}
    (OUT/'miss_audit.json').write_text(json.dumps(result,indent=2))
    print(result)
