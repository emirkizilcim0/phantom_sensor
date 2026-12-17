"""Recount the registered endpoints without the training or evaluation modules."""
import json
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[2]/'slam_out/v6_next/transfer_04'

def read(k):return json.loads((root/k).read_text())

def main():
    z=dict(np.load(root/'new.npz'))
    q=dict(np.load(root/'decisions.npz'))
    report=read('scores.json')
    settings=read('rank_selection.json')
    rows=z['rows']
    rid=rows[:,0].astype(int)
    y=z['y']
    p=z['proposals'][rid]
    w=rows[:,3].astype(int)
    hit=((p-y[:,None])**2).sum(-1)<4
    n=len(hit)
    assert len(set(z['names']))==28
    assert n==869*8 and len(np.unique(rows[:,[0,1,3]],axis=0))==869*4
    assert set(np.unique(rows[:,3]))=={0,1,2,3}
    assert len(np.unique(rows[:,4]))==n
    def balanced(a):return float(.5*a[y[:,1]>0].mean()+.5*a[y[:,1]<=0].mean())
    order=(z['prior'][rid]+settings['natural']['experimental']*q['rf_natural']).argmax(-1)
    assert np.array_equal(q['natural'],order)
    a=hit[np.arange(n),order]
    b=hit[:,0]
    perm=np.zeros(n)
    for i in range(28):
        for j in range(4):
            k=(rid==i)&(w==j)
            perm[k]=hit[k][:,order[k]].mean(1)
    for name,v in [('natural',a),('map',b),('shuffled',perm),('top3',hit.any(-1))]:
        assert abs(report['first'][name]-balanced(v))<1e-8
    m=read('rooms.json')
    for i,k in enumerate(z['names']):
        g=rid==i
        np.testing.assert_allclose(y[g]+[2,0],np.array(m[k]['positions'])[rows[g,1].astype(int)],atol=1.e-6)
        assert len(np.unique(p[g][0],axis=0))==3
        assert np.min(np.linalg.norm(y[g]-z['donor'][g],axis=-1))>=.99999
    assert (q['geometry'][:,:,:,0]>=q['geometry'][:,:,:,1]).all()
    assert (q['geometry'][:,:,:,1]>=q['geometry'][:,:,:,2]).all()
    geo=q['geometry']
    counts=lambda ar:[int(ar.sum()),len(ar)]
    changes=order!=0
    stats=dict(trials=n,changed=int(changes.sum()),helped=int((a&~b).sum()),hurt=int((b&~a).sum()),
               tie_change=int(((a==b)&changes).sum()),floor=counts(geo[:,1,:,0].flatten()),
               clear=counts(geo[:,1,:,1].flatten()),hidden=counts(geo[:,1,:,2].flatten()),
               valid_hit_first=balanced(a&geo[rid,1,order,2]),
               valid_hit_any=balanced((hit&geo[rid,1,:,2]).any(1)))
    assert stats['changed']==stats['helped']+stats['hurt']+stats['tie_change']
    print(stats)
    with (root/'verification.json').open('x') as fp:json.dump(stats,fp,indent=2)
if __name__=='__main__':main()
