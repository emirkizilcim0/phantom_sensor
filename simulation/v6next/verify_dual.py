"""Headless Pygame checks for the T26 single-sector operating point."""
import time
import t6_smoke as smoke
import torch
import numpy as np
from search_compare import SearchCompare
from models.walk_sensing import XY
from models.funnel import contains
DOC=smoke.ROOT/'docs/reports/transfer_28_2026-12-19'

def compare():
    import t26_eval as e
    rows=e.t.w.read(e.tf.OUT/'val.json')
    for row in rows[:3]:
        name=row['name']
        base=e.tf.BASE
        b=np.load(base/(name+'_trip.npz'))
        data=np.load(base/(name+'_radio.npz'))
        cached=torch.load(e.tf.FEAT/(name+'.pt'),weights_only=False,map_location='cpu')
        ref=e.model(cached['z']['moving_causal'])
        scans=[e.t.ev.t.tr.t.s.scan(r,name+str(j)) for j,r in enumerate(b['ranges'])]
        noise=np.random.default_rng([row['seed'],0,121]).standard_normal((3,8,400,52),dtype=np.float32)
        radio=np.abs(data['clean'][:3]+.02*data['empty'][:3].mean(-1)[:,:,None,None]*noise)
        c=SearchCompare(b['tx']);c.select_dual(True)
        for i in range(8):
            c.clear()
            for j,now in enumerate((3.99,10.99,20.24)):
                c.begin_stop()
                c.infer(now,b['poses'][j],scans[j][None],radio[j,i],.9,.5,True)
                assert ('t26' in c.outputs)==(j==2)
            ans=c.outputs['t26']
            assert np.isclose(ans['heat'].sum(),1.) and (ans['heat']>=0).all()
            assert np.allclose(ans['regions']-ans['origin'],XY[ref['ids'][i]],atol=1e-5)
            assert len(ans['sectors'])==1
            assert contains(ans['sectors'][0],ans['origin'],ans['regions'][0])
            for f,key in zip(ans['sectors'],('single',)):
                assert np.allclose(list(f.values()),ref[key][i],atol=1.e-5),(i,f,ref[key][i])
        tic=time.perf_counter()
        c.infer(20.74,b['poses'][2],scans[2][None],radio[2,-1],.9,.5,True)
        assert len(c.stops)==3 and len(c.scans)==3
        print(name,'8/8 match, refresh ms',round((time.perf_counter()-tic)*1000),flush=True)
        c.begin_stop()
        c.infer(45.,b['poses'][2],scans[2][None],radio[2,-1],.9,.5,True)
        assert len(c.scans)==1 and 't26' not in c.outputs

def ui(w):
    # Simulate the two previous stops for a display-only regression using
    # the headless test fixture. This is not a localization benchmark.
    s=w.sim;assistant=s.walk_assist;c=assistant.compare
    w.ui.select('t26')
    assert 'walk' not in s.out
    history=c.mobile.history[-1]
    for i in range(2):
        row=list(history)
        row[-1]-=7*(i+1)
        shift=np.array([1.,float(i)])
        row[4]=history[4]-torch.tensor(shift,dtype=torch.float32)
        c.mobile.history.appendleft(tuple(row))
        c.stops.appendleft(s.out['robot']+shift)
        c.scans.appendleft(c.scans[-1].clone())
    w.ui.select('mobile');w.ui.select('t26')
    assert s.out['walk']['active'] and len(s.out['walk']['sectors'])==1
    w.ui.until=0
    w.show_truth=False
    w.draw()
    DOC.mkdir(exist_ok=True,parents=True)
    w.pg.image.save(w.screen,str(DOC/'ui_fixture.png'))
    assert len(w.funnels)==1
    saved=s.out.copy()
    saved_heat=w.ui.heat
    w.ui.heat=False
    robot=s.out['robot']
    for count in range(5):
        s.out.pop('walk',None)
        s.out['funnel']=None
        people=[dict(id=j+1,xy=robot+delta,status='LoS' if j==1 else 'NLoS',
                     dist=np.linalg.norm(delta)) for j,delta in enumerate(([3.,1.],[-2.,2.],[1.,-3.],[-3.,-1.])[:count])]
        s.out['people']=people
        for truth in (True,False):
            w.show_truth=truth
            w.draw()
            assert len(w.funnels)==count
            assert len({f['color'] for f in w.funnels})==count
            for p,f in zip(people,w.funnels):
                assert p['id']==f['track'] and contains(f,robot,p['xy'])
        if count==2:
            w.caption=('Two simulated track outputs','Display test only. One hidden track and one visible track.')
            w.draw()
            w.pg.image.save(w.screen,str(DOC/'two_tracks_fixture.png'))
            w.caption=None
            colors={f['track']:f['color'] for f in w.funnels}
            # Keep the second track when the first leaves, then introduce
            # another ID that used to collide with it in the four-color palette.
            other=dict(people[0],id=6)
            for group in ([people[1]],[other,people[1]],[people[1],other]):
                s.out['people']=group
                w.draw()
                for f in w.funnels:
                    assert f['color']==colors.setdefault(f['track'],f['color'])
                assert len({f['color'] for f in w.funnels})==len(group)
    s.out.update(saved)
    w.ui.heat=saved_heat
    for mode in ('default','t10','temporal','mobile','t26'):
        w.ui.select(mode)
        w.heading_up=not w.heading_up;w.draw()
        assert assistant.mode==mode
        assert ('sectors' in s.out.get('walk',{}))==(mode=='t26')
        if s.out.get('walk',{}).get('active'):
            f,=w.funnels
            assert contains(f,f['origin'],s.out['walk']['regions'][0])
    assistant.last_seen=s.t
    assistant.previous_visible=True
    assistant.tracker_sector={'state':'track'}
    assistant.clear_scene()
    assert np.isneginf(assistant.last_seen) and not assistant.previous_visible
    assert assistant.tracker_sector is None and assistant.current is None
    assert not c.stops and not c.scans and not c.outputs
if __name__=='__main__':
    import sys
    torch.set_num_threads(2)
    if '--ui' in sys.argv:smoke.main(False,ui)
    else:compare()
