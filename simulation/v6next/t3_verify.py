"""Reproduce the map-only forward pass on CPU, check paired metrics and layout separation."""
from multiprocessing import Pool
import numpy as np
from t3_rooms import pb,digest
from t3_audit import OUT,save,read

def layout(i):
    return digest(pb.build(523000+i,v2=(i%5==0))[0]['occ'])

def main():
    with Pool(4) as pool:
        hashes=set(pool.map(layout,range(256)))
    from t3_infer import Searcher
    import torch
    torch.set_num_threads(2)
    search=Searcher()
    new=read(OUT/'new.json')
    more=read(OUT/'replication/manifest.json')
    assert len(hashes)==256
    for r in [*new.values(),*more.values()]:
        assert r['digest'] not in hashes
        hashes.add(r['digest'])
    z=np.load(OUT/'predictions.npz')
    rows=z['rows']
    target=z['target']
    first=(target[:,1]>0)
    m=read(OUT/'scores.json')
    err=0.
    for i,name in enumerate(z['names']):
        t=rows[:,0]==i
        assert np.allclose(np.array(new[name]['positions'])[rows[t,1].astype(int)],target[t]+[2.,0.],atol=1e-5)
        view=np.load(OUT/'buildings'/f'maps_{name}.npz')['DIV5'][-1,:2]
        pred=search(view,new[name]['stops']['c'][0])
        err=max(err,float(np.abs(z['map'][t]+[2.,0.]-pred).max()))
        assert len(np.unique(pred,axis=0))==3
    assert err<1e-4,err
    for k in ['old_csi','old_nocsi','x','map','shuffled','b3','off','swap']:
        d=np.linalg.norm(z[k]-target[:,None],axis=2)
        for j,h in [('top3',d.min(1)<2),('within_2',d[:,0]<2)]:
            assert abs((h[first].mean()+h[~first].mean())/2-m['overall'][k][j])<1e-6
    report=dict(layout_hashes=len(hashes),cpu_max_diff_m=err,models_recounted=8,positions=len(target)//8)
    print(report)
    save(OUT/'verification.json',report)

if __name__=='__main__':main()
