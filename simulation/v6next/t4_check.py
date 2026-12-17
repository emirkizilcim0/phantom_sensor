"""Preflight invariance, input integrity, geometry frames and split audit. CPU only."""
import numpy as np
import torch
from t4_signal import TL,OUT,PREV,read,save,feature,placement,rooms
from t3_audit import OLD

def main():
    torch.set_num_threads(2)
    gen=lambda:torch.Generator().manual_seed(98)
    z=torch.randn(10,1000,52,dtype=torch.complex64,generator=gen())
    def run(**kw):return TL.L.impair(z,gen(),torch.ones(len(z))*25,**kw)
    h=run(return_iq=True)
    assert torch.equal(h.abs().float(),run())
    x=feature(h)
    assert x.shape==(2,5,68) and x.isfinite().all()
    torch.testing.assert_close(x[0],feature(h[:5])[0],atol=1e-4,rtol=1e-4)
    perm=torch.tensor([2,0,3,4,1])
    torch.testing.assert_close(x[0,perm],feature(h[perm])[0],atol=1e-4,rtol=1e-4)
    hist=read(OLD/'manifest.json')['rooms']
    fresh=read(OUT/'rooms.json')
    buildings=lambda d,key:{r['area'] for r in d.values() if r['part']==key}
    train=buildings(hist,'train')|buildings(fresh,'extra')
    val=buildings(hist,'val')
    test=buildings(fresh,'new')
    assert not train&test and not val&test and not val&train
    assert len(test)==28 and len(fresh)==44
    for name,r in fresh.items():
        f=r['frame']
        p=np.array(r['positions'])@np.stack([f['u'],f['v']])+f['origin']
        assert np.max(np.abs(p-r['positions_world']))<1e-7
        assert all(win['k1']-win['k0']==1000 for win in r['routes']['DIV5']['windows'])
    rr=rooms('val')
    a=placement(rr)
    b=placement([{k:v for k,v in r.items() if k not in ['positions','pos_world','inc','out','empty']} for r in rr])
    assert np.array_equal(a['proposals'],b['proposals'])
    assert np.all(np.diff(a['prior'].max(1)[:,None]-a['prior'][:,:1],axis=0)==0)
    report=dict(rx_amplitude_exact=True,stop_equivariance=True,no_site_leak=True,
        unique_train=len(train),unique_val=len(val),unique_test=len(test),sites=sum(r['n'] for r in fresh.values() if r['part']=='new'))
    print(report)
    save(OUT/'preflight.json',report)
if __name__=='__main__':main()
