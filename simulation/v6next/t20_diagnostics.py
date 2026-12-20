"""Post-run simulator diagnostics only. No deployment inputs."""
import numpy as np
import json
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'slam_out/v6_next/transfer_20'
base=Path('D:/kiroshi_cache/v6_next/transfer_20')
a=np.load(out/'test_predictions.npz')
rooms=json.loads((out/'test.json').read_text())
result={}
for route in ('bend','line','stay'):
    fields=[]
    for r in rooms:
        with np.load(base/route/(r['name']+'_radio.npz')) as z:
            x=z['clean']
            fields.append(np.ptp(x,axis=2).max(-1).T)
    change=np.concatenate(fields)>0
    dist=a[route+'_T20_dist'][:,0]
    def summary(mask):
        return dict(n=int(mask.sum()),median=float(np.median(dist[mask])),over6=float((dist[mask]>6).mean())) if mask.any() else dict(n=0)
    result[route]=dict(flat_by_stop=(~change).sum(0).tolist(),
        final_flat=summary(~change[:,-1]),final_dynamic=summary(change[:,-1]),
        all_flat=summary(~change.any(1)),all_dynamic=summary(change.all(1)))
y=a['bend_target']
for k,v in [('rx',y),('tx',y-a['bend_tx'][:,-1])]:
    gaps=np.abs(np.diff(np.linalg.norm(v,axis=-1))[::2])
    result[k]=dict(max_gap=float(gaps.max()),median_gap=float(np.median(gaps)))
(out/'diagnostics.json').write_text(json.dumps(result,indent=2))
print(result)
