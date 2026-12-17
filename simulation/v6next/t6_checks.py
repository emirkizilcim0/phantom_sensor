"""Regression checks for independent heads, voice of the tracker and expiration of the walking estimate."""
from t6_walk import *
from types import SimpleNamespace
import torch
from walk_assist import WalkAssist
from models.funnel import contains
torch.set_num_threads(1)
def main():
    meta=read(OUT/'rooms.json')[0]
    name=meta['name']
    z=np.load(OUT/(name+'.npz')); r=z['robot']
    a=np.load(OUT/'radio'/(name+'.npy'))[0]
    b=np.load(OUT/'replay'/(name+'.npz'))
    f=SimpleNamespace(localization_peak=None,FUNNEL_MEMORY_S=10)
    s=WalkAssist(z['tx'])
    for end in range(50,800,50):
        s.segment(a[:end])
        if end<400:assert not s.pending
    assert len(s.history)==8
    s.segment(a)
    rec=b['rec'][0,-1]
    d=b['scans'][0,-1]
    actual=s.infer(d,0.,r,rec)
    other=s.infer(d,0.,r,np.zeros(14))
    assert actual['wifi']==other['wifi'] and actual['wifi']>.5
    assert np.array_equal(actual['regions'],other['regions'])
    s.pending=False;s.current=actual
    def check(people,t,visible=0):
        report=dict(people=people,count_visible=visible,funnel=None)
        s.update(t,d,0,r,f,report)
        assert report['people'] is people
        return report
    out=check([],8)
    assert out['walk']['active'] and not out['people']
    h=dict(status='NLoS',xy=r+np.array([1.,3.]))
    out=check([h],8.2)
    assert np.allclose(out['walk']['regions'][0],h['xy'])
    assert contains(out['funnel'],r,h['xy'])
    assert not check([h,h],8.4)['walk']['active']
    v=dict(status='LoS',xy=r+[1.,0])
    assert not check([v],9,1)['walk']['active']
    assert not check([v],9.2,1)['walk']['active']
    assert not check([h],13)['walk']['active']
    assert check([h],20)['walk']['active']
    for i in range(11):s.segment(a[:400])
    assert len(s.history)==9
    s.reset()
    assert 'walk' not in check([],21)
    assert s.infer(d,0,r,rec) is None
    print('PASS: independent heads, track priority, multi-person, memory, activity-only, bounded history, reset')
if __name__=='__main__':main()
