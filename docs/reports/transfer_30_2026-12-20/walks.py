"""Per-walk gain and harm ledger recomputed from saved ids and endpoints."""
import csv
from pathlib import Path
import numpy as np
from audit import OUT,read,ref,inside
HERE=Path(__file__).resolve().parent
def rows(part):
    with np.load(OUT/(part+'_predictions.npz')) as pack:d=dict(pack)
    with np.load(OUT/('review_'+part+'.npz')) as pack:ctrl=dict(pack)
    y=d['target'];n=len(y)
    manifest=read(OUT/(part+'.json'))
    changes=read(OUT/(part+'_report.json'))['changes']
    hits=inside(d['sector'],y)
    by=[]
    for i in range(n):
        rec=dict(split=part,building=manifest[i//8]['name'],walk=i%8,size_m=d['size'][i],walker_in_funnel=int(hits[i]))
        for name,grid in [('base',d['ids']),('t30',d['full']),('rule',ctrl['geometry_rule']),('swap_fixed',d['fixed_full'])]:
            err=np.linalg.norm(ref.XY[grid[i]].astype(float)-y[i],axis=1)
            valid=d['ok'][i,grid[i,0]]
            rec[name+'_id']=grid[i,0]
            rec[name+'_error_m']=round(err[0],6)
            rec[name+'_over6']=int(err[0]>6)
            rec[name+'_first']=int(err[0]<2)
            rec[name+'_valid']=int(valid)
            rec[name+'_valid_hit']=int(valid and err[0]<2)
            rec[name+'_any3']=int(err.min()<2)
        rec['shift_m']=round(np.linalg.norm(ref.XY[rec['base_id']].astype(float)-ref.XY[rec['t30_id']]),6)
        rec['large_error_change']={1:'rescued',0:'unchanged',-1:'introduced'}[rec['base_over6']-rec['t30_over6']]
        by.append(rec)
    for k,want in changes.items():
        a=np.array([r['t30_'+k]-r['base_'+k] for r in by])
        assert [int((a>0).sum()),int((a<0).sum())]==want
    return by
if __name__=='__main__':
    result=rows('test')+rows('matched')
    with (HERE/'walks.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]))
        w.writeheader();w.writerows(result)
    print(len(result),'walks verified')
