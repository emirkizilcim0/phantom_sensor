"""Validate controls and prediction isolation before test generation."""
import torch
import numpy as np
from t19_eval import m,s,t,OUT,angle,gap,load,assess,inference,N
if __name__=='__main__':
    torch.set_num_threads(3)
    m.verify()
    assert m.hashes()==t.w.read(OUT/'lock.json')
    z=m.data('val')
    y=z['target'][:,-1]
    a,b=m.pairs(y)
    assert (a//N==b//N).all() and (a<b).all()
    assert (gap(angle(y[a]),angle(y[b]))>=torch.pi/2).all()
    assert ((y[a].norm(dim=1)-y[b].norm(dim=1)).abs()<=.5).all()
    cue=torch.nn.functional.one_hot(m.bins(y,True),16).float()
    assert (m.margin(cue,y,(a,b))==2).all()
    assert (m.margin(cue*0,y,(a,b))==0).all()
    weights=load(OUT/'weights.pt')
    choice=t.w.read(OUT/'choice.json')
    first,heads=inference(s.blind(z),weights,choice)
    other=dict(z,target=z['target'].roll(1,0),ok=~z['ok'],connected=~z['connected'])
    second,heads2=inference(s.blind(other),weights,choice)
    assert all(torch.equal(first[k],second[k]) for k in first)
    assert all(torch.equal(heads[k],heads2[k]) for k in heads)
    report,_=assess(z,first,heads)
    for k,v in t.w.read(OUT/'validation.json').items():assert np.isclose(report['scores']['T19'][k],v)
    m.save('validation_checks.json',report)
    print('PASS: same-room pair geometry, planted direction and tie, label isolation, validation replay')
    print(report['pairs'])
