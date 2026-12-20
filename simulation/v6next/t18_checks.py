"""Validation-only checks, including independence from previous-hit labels."""
import numpy as np
import torch
from t18_eval import h,s,t,evaluate,load,OUT,predictors

if __name__=='__main__':
    torch.set_num_threads(3)
    h.verify()
    assert h.lock()==t.w.read(OUT/'lock.json')
    z=h.data('val')
    states=load(OUT/'models.pt');cfg=t.w.read(OUT/'choice.json')
    result,a=evaluate(z,states,cfg)
    assert cfg[0]['validation']==len(z['ok'])-result['scores']['T14']['cumulative'][0]
    assert cfg[1]['validation']==len(z['ok'])-result['scores']['T18']['cumulative'][1]
    altered=dict(z,target=z['target'].roll(1,0),ok=~z['ok'],connected=~z['connected'])
    methods,_,_=predictors(s.blind(altered),states,cfg)
    assert np.array_equal(a['T18_ids'],methods['T18'].numpy())
    assert np.array_equal(a['T14_ids'][:,0],a['T18_ids'][:,0])
    for k,v in t.w.read(OUT/'validation.json').items():
        assert np.isclose(v,result['scores']['T18'][k]),k
    h.save('validation_checks.json',result)
    print('PASS: conditional counts, T14 first pick, three distinct centers, label isolation and validation replay')
    for key in ('T14','T18'):print(key,result['scores'][key]['cumulative'])
