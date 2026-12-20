"""Replay an identical recorded radio stream through serial and threaded inference."""
import threading
from unittest.mock import patch
import numpy as np
import t6_smoke as replay
import robot_rx_interactive as ri
from rx_pipeline import ScanPipeline


def capture(s):
    o=s.out
    items=[s.t,s.csi.get('packets',0),s.csi_view()['score'],o['status'],o['p_person'],
           o['p_presence_net'],o['p_localization_net'],o['lidar_score']]
    arrays=[o['belief'].copy(),o['robot'].copy()]
    for p in o['people']:
        items.extend([p['status'],p['dist']])
        arrays.append(p['xy'].copy())
    for k,v in sorted(s.walk_assist.compare.outputs.items()):
        items.extend([k,v['alert'],v['value']])
        arrays.extend([np.asarray(v['regions']).copy(),np.asarray(v['heat']).copy()])
    if o.get('funnel'):
        items.extend(o['funnel'][key] for key in ('direction','near','far','width_deg') if key in o['funnel'])
    return items,arrays


def run(threaded):
    original=ri.Simulator.step
    pipeline=None
    results=[]
    def step(s,dt):
        nonlocal pipeline
        if not dt or threading.current_thread() is not threading.main_thread():
            return original(s,dt)
        if threaded:
            if not pipeline:pipeline=ScanPipeline(s)
            previous=pipeline.view
            last,stored=capture(previous)
            pipeline.submit(dt)
            pipeline.collect()
            unchanged,arrays=capture(previous)
            assert unchanged==last and len(arrays)==len(stored)
            assert all(np.array_equal(p,q) for p,q in zip(stored,arrays))
            view=pipeline.view
            assert view.t==s.t
        else:
            original(s,dt)
            view=s
        results.append(capture(view))
        return s.out
    def drive(w):
        w.sim.keys={'a'}
        for _ in range(8):w.sim.step(ri.SCAN_DT)
    try:
        with patch.object(ri.Simulator,'step',step):
            replay.main(False,lambda w:None,drive)
    finally:
        if pipeline:pipeline.close()
    return results


if __name__=='__main__':
    serial=run(False)
    threaded=run(True)
    assert len(serial)==len(threaded)>0
    for i,((a,x),(b,y)) in enumerate(zip(serial,threaded)):
        assert a==b,(i,a,b)
        assert len(x)==len(y) and all(np.array_equal(p,q) for p,q in zip(x,y)),i
    print('PASS serial vs threaded',len(serial),'steps',sum(len(x) for a,x in serial),'arrays, exact equality')
