"""Post-test diagnostic only: rerank flagged predictions with the old window at time zero."""
from pathlib import Path
import numpy as np
import json
OUT=Path(__file__).resolve().parents[2]/'slam_out/v6_next/transfer_16'
a=np.load(OUT/'test_predictions.npz')
w=a['warn']
assert np.array_equal(a['policy_ids'][~w],a['immediate_ids'][~w])
assert np.array_equal(a['policy_ids'][w],a['selected_ids'][w])
grid=np.stack(np.meshgrid(*[(np.arange(24,dtype=np.float32)-11.5)*.60]*2),-1).reshape(-1,2)
ids=np.where(w[:,None],a['repeat_ids'],a['immediate_ids'])
dist=np.linalg.norm(grid[ids]-a['initial'][:,None],axis=-1)
old=a['immediate_at']
rng=np.random.default_rng(1617)
ix=(rng.integers(32,size=(5000,32,1))*8+np.arange(8)).reshape(5000,-1)
def stats(d,axis=-1):
    return np.stack([np.median(d[...,0],axis),np.percentile(d[...,0],90,axis),
                     (d[...,0]<2).mean(axis),(d.min(-1)<2).mean(axis),(d[...,0]>6).mean(axis)])
def paired(x,y):
    v=stats(x[ix])-stats(y[ix])
    return np.column_stack([stats(x)-stats(y),np.percentile(v,[2.5,97.5],axis=1).T]).tolist()
report=dict(order=['median','p90','first','any3','over6'],no_wait=stats(dist).tolist(),
            no_wait_vs_immediate=paired(dist,old),policy_vs_no_wait=paired(a['policy_at'],dist),
            policy_vs_immediate=paired(a['policy_at'],old))
for key in ['held','repeat','shuffled']:
    valid=w[ix].any(1)
    mask=w[ix[valid]]
    def med(d):
        return np.nanmedian(np.where(mask,d[ix[valid],0],np.nan),axis=1)
    report['flagged_median_interval_vs_'+key]=np.percentile(med(a['selected_final'])-med(a[key+'_final']),[2.5,97.5]).tolist()
print(report)
(OUT/'exploratory.json').write_text(json.dumps(report,indent=2))
