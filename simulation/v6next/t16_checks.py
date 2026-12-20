"""Replay development predictions and check the timing and warning controls."""
import torch
import numpy as np
from t16_eval import u,evaluate,t,OUT

if __name__=='__main__':
    torch.set_num_threads(3)
    u.verify()
    assert u.lock()==t.w.read(OUT/'lock.json')
    cfg=t.w.read(OUT/'decision.json')
    states=torch.load(OUT/'update.pt',weights_only=True,map_location='cpu')
    z,r,h,y=u.observations('val')
    report,a=evaluate(z,r,h,y,states,cfg)
    assert report['warnings']==cfg['flagged']
    for method,metrics in cfg['validation'].items():
        for k,v in metrics.items():
            assert abs(report['groups']['flagged'][method][k]-v)<1.e-5
    w=a['warn']
    for key in ('ids','at'):
        assert np.array_equal(a['policy_'+key][~w],a['immediate_'+key][~w])
        assert np.array_equal(a['policy_'+key][w],a['selected_'+key][w])
    assert report['groups']['at_decision']['immediate']['first']==t.w.read(u.f.OUT/'validation.json')['T14']['first']
    print('PASS: lock, validation replay, T14 identity, high-risk only decisions and timing')
