"""Headless simulator verification from a recorded training listen, or --live for GPU worker."""
import os
os.environ['SDL_VIDEODRIVER']='dummy'
os.environ['SDL_AUDIODRIVER']='dummy'
import types
from t6_walk import *
DOC=ROOT/'docs/reports/walking_2026-12-17'
def gpu_worker(*args):
    import robot_rx_interactive as ri
    sim.AREA_DIR=AREAS
    ri.csi_worker(*args)
def radio(conn,area,box,tx,rays,depth,people):
    # Data already rendered by the identical Pygame worker.
    a=np.load(OUT/'radio'/(area+'.npy'))[0]
    conn.send(('ready',))
    while True:
        msg=conn.recv()
        if msg is None:return
        if msg[0]=='start':
            conn.send(('empty',msg[-1],None))
            for chunk in np.split(a,16):conn.send(('seg',msg[-1],chunk))

def main(live, inspect_window=None, after_drive=None):
    import torch
    torch.set_num_threads(2)
    import robot_rx_interactive as ri
    import robot_rx_pygame as pg
    from unittest.mock import patch
    meta=read(OUT/'rooms.json')[0]
    z=np.load(OUT/(meta['name']+'.npz'))
    sim.AREA_DIR=AREAS
    # Scripted scene setup only. The assistant never receives the scene or the trajectory.
    args=types.SimpleNamespace(area=meta['name'],window=meta['window'],tx=z['tx'],checkpoints=ROOT/'slam_out',
        view=8.,rays=200000,depth=5,seed=7,people=4,on_field=1,come_and_go=False,system='multi',
        walks=[z['walk'][0]]*4,condition='clear',selftest=False,demo=False,record=None,t5_locator=False,walk_assist=True)
    init_step=ri.Simulator.step
    def initial(s,dt):
        s.pose[:2]=z['robot'];s._origin=s.pose.copy()
        s.fusion=type(s.fusion)(args.checkpoints,s.pose[:2],s.tx[:2])
        s.cells=s.fusion.cells
        return init_step(s,dt)
    with patch.object(ri.Simulator,'step',initial),patch.object(ri,'csi_worker',gpu_worker if live else radio):
        w=pg.Window(args)
    s=w.sim
    try:
        assert s.walk_assist is not None
        s.last_drive=-10.
        limit=time.monotonic()+105
        seen=[]
        while time.monotonic()<limit:
            s._poll_worker()
            assert s.csi['state']!='error',s.csi.get('error')
            if s.csi['state']=='starting':time.sleep(.04);continue
            # Don't advance ahead of the next complete segment.
            if s.csi['state']=='streaming' and not s.csi['queue']:
                time.sleep(.012);continue
            s.step(ri.SCAN_DT)
            if 'walk' in s.out:
                q=s.out['walk']
                assert len(q['regions'])==3 and np.isfinite(q['regions']).all()
                if s.csi['packets'] not in seen:seen.append(s.csi['packets'])
            if s.csi.get('packets',0)>=800:break
        assert seen==list(range(400,801,50)),seen
        q=s.out['walk']
        print('walk',q['wifi'],q['alert'],s.out['truth'],s.out['status'],s.walk_assist.last_seen,
              [(round(h['t'],2),h['truth'],h['status']) for h in s.history if h['status']=='LoS'][:8])
        assert q['active'],q.keys()
        from models.funnel import contains
        assert contains(s.out['funnel'],s.out['robot'],q['regions'][0])
        before=q['regions'].copy()
        DOC.mkdir(exist_ok=True,parents=True)
        for truth in (True,False):
            w.show_truth=truth;w.detail=True;w.heading_up=truth;w.draw()
            assert np.array_equal(before,s.out['walk']['regions'])
            if not live and not truth and inspect_window is None:w.pg.image.save(w.screen,str(DOC/'pygame.png'))
        if inspect_window:inspect_window(w)
        s.keys={'w'};s.step(ri.SCAN_DT)
        assert 'walk' not in s.out and not s.walk_assist.history
        if after_drive:after_drive(w)
        print('PASS',seen,'reset after motion, both overlays, active search',flush=True)
    finally:
        s.close();w.pg.quit()
if __name__=='__main__':main('--live' in sys.argv)
