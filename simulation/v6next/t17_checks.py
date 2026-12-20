"""Run on validation only. Verify label and fourth-observation isolation."""
import torch
import numpy as np
import t17_eval as e
from t17_fit import t,u,OUT

if __name__=='__main__':
    torch.set_num_threads(3)
    e.s.verify()
    assert e.s.lock()==t.w.read(OUT/'lock.json')
    z=e.s.data('val')
    cfg=t.w.read(OUT/'choice.json')
    states=e.load(OUT/'models.pt')
    extra=e.fourth('val')
    report,a=e.assess(z,states,cfg,extra)
    for name,m in t.w.read(OUT/'validation.json').items():
        for k,v in m.items():
            assert np.isclose(report['scores'][name][k],v),(name,k)
    altered=dict(z,ok=~z['ok'],connected=~z['connected'],target=z['target'].roll(1,0))
    _,b=e.assess(altered,states,cfg,tuple(v.roll(1,0) for v in extra))
    for k in ('T17_ids','T17_heat','risk','warn','budget'):
        assert np.array_equal(a[k],b[k])
    assert (a['budget']*.36<=a['area']*.88).all()
    assert np.array_equal(a['T16_ids'][~a['warn']],a['T14_ids'][~a['warn']])
    print('PASS: baseline replay, labels, observation isolation, budgets and warning routing')
