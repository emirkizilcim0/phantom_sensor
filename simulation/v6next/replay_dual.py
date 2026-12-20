"""Render the actual UI at one T23 validation endpoint, replaying the three recorded
stops in their recorded coordinate frame. This bypasses live navigation and RF generation."""
import os
os.environ['SDL_VIDEODRIVER']='dummy'
os.environ['SDL_AUDIODRIVER']='dummy'
import multiprocessing as mp
import types,zlib
from unittest.mock import patch
import torch
import numpy as np
import t23_data as data
import robot_rx_interactive as ri
import robot_rx_pygame as pg
from walk_assist import WalkAssist

def main():
    torch.set_num_threads(2)
    doc=pg.ROOT/'docs/reports/transfer_28_2026-12-19'
    doc.mkdir(exist_ok=True,parents=True)
    for row in data.w.read(data.OUT/'val.json'):
        name=row['name']
        with np.load(data.BASE/(name+'_trip.npz')) as file:trip=dict(file)
        with np.load(data.BASE/(name+'.npz')) as file:box=file['box']
        with np.load(data.BASE/(name+'_radio.npz')) as file:
            noise=np.random.default_rng([row['seed'],0,121]).standard_normal((3,8,400,52),dtype=np.float32)
            raw=np.abs(file['clean'][:3]+.02*file['empty'][:3].mean(-1)[:,:,None,None]*noise)
        tx=trip['tx']
        p=trip['poses']
        args=types.SimpleNamespace(area=name,window=box,tx=tx,checkpoints=pg.ROOT/'slam_out',
            view=8.,rays=200000,depth=5,seed=7,people=1,on_field=1,come_and_go=False,system='multi',
            walks=[trip['paths'][0]],condition='clear',selftest=False,demo=False,record=None,t5_locator=False,
            walk_assist=True,search_model='t26')
        original=ri.Simulator.step
        def init(s,dt):
            s.pose[:2]=p[2];s._origin=s.pose.copy();s.tx[:2]=tx
            s.fusion=type(s.fusion)(args.checkpoints,p[2],tx)
            s.cells=s.fusion.cells
            s.walk_assist=WalkAssist(tx,mode='t26',compare=True)
            s.t=20.24001
            return original(s,dt)
        with patch.object(mp,'Process'),patch.object(ri.Simulator,'step',init):
            w=pg.Window(args)
        s=w.sim
        try:
            assert s.out['truth']=='NLoS'
            a=s.walk_assist
            s.fusion=type(s.fusion)(args.checkpoints,p[0],tx)
            a.previous_visible=False
            for j in range(3):
                a.reset()
                s.fusion.csi_stop()
                s.fusion.csi_start(p[j])
                s.csi.update(state='streaming',t0=data.START[j]/100,packets=0,buffer=[],queue=[],ready=True,done=0,rx=p[j])
                angles,base=data.w.lc.to_rplidar(trip['ranges'][j])
                rng=np.random.default_rng(zlib.crc32(f'scan|{name}{j}'.encode()))
                chunks=np.split(raw[j,0],8)
                for step in range(1,23):
                    now=data.START[j]/100+step*3.99/22
                    while s.csi['packets']//50<step*8//22:
                        s._add_segment(chunks[s.csi['packets']//50])
                    ds=np.where(base>0,base+rng.normal(0,10,len(base)),0)
                    az,ds=s.fusion.clean(angles,ds,0.)
                    s.fusion.scan(now,ri.SCAN_DT,az,ds,p[j],0.,False)
                    rep=s.fusion.report(now,p[j])
                    a.update(now,ds,0,p[j],s.fusion,rep)
                s.out.update(rep,lidar_score=s.fusion.detection_score)
                print(name,j,len(a.compare.stops),(a.current or {}).get('alert'),a.last_seen,flush=True)
            q=s.out.get('walk',{})
            if not q.get('active'):continue
            assert len(q['sectors'])==1 and q['policy']=='t26'
            assert np.allclose(s.out['person'],trip['paths'][0,-1])
            w.draw()
            assert len(w.funnels)==1
            w.pg.image.save(w.screen,str(doc/'t28_single.png'))
            print(name,'validation replay',q['wifi'],q['sectors'])
            return
        finally:
            s.close();w.pg.quit()
    raise RuntimeError('No alert on sampled validation walks')
if __name__=='__main__':main()
