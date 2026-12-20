"""Training-side negative controls, live baseline parity, and evaluation smoke."""
import torch
import numpy as np
import t15_fit as f
from t15_fit import t
from t15_eval import evaluate

if __name__=='__main__':
    torch.set_num_threads(3)
    assert t.hashes()==t.w.read(t.OUT/'lock.json')
    z=f.data('val',True)
    x,a,b=f.features(z)
    # Exact same missions as the earlier T14 validation report.
    for name,pair in [('T12',a),('full',b)]:
        ref=t.w.read(t.OUT/'validation.json')[name]
        for key,v in t.measure(pair[0],z)[0].items():
            assert np.isclose(ref[key],v),(name,key,ref[key],v)
    z={k:v[:24] for k,v in z.items()}
    blind={k:v for k,v in z.items() if k in t.KEYS}
    x2,*_=f.features(blind)
    torch.testing.assert_close(x[:24],x2,rtol=.0003,atol=.0003)
    net=f.RiskFusion()
    loss=f.objective(net,x2,f.labels(z))
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())
    with torch.no_grad():
        report,arrays=evaluate(z,[net.state_dict()],dict(params=[1,1],risk_quartiles=[.1,.2,.3]))
        assert report['walks']==24 and arrays['T15_dist'].shape==(24,3)
        assert (arrays['budget']*.36<=arrays['sector_area']).all()
        assert np.allclose(arrays['T15_heat'].sum(1),1.)
    print('PASS: frozen validation parity, label isolation, gradients, paired evaluation, cell budgets')
