"""Replay actual Pygame receiving, renderer and reset behaviour. No GUI required."""
import os,sys
os.environ['SDL_VIDEODRIVER']='dummy'
os.environ['SDL_AUDIODRIVER']='dummy'
from unittest.mock import patch
from pathlib import Path
import numpy as np
import t6_smoke as smoke
from t6_walk import ROOT
import torch

DOC=ROOT/'docs/reports/t11_2026-12-17'
def run(mode):
    from walk_assist import WalkAssist
    import robot_rx_pygame as pg
    orig=pg.Window.__init__
    def init(self,args):
        args.search_model=mode
        return orig(self,args)
    before=WalkAssist.reset
    def reset(self):
        before(self)
        assert not self.experimental.frames
    prior=WalkAssist.infer
    seen=[]
    def infer(self,*args):
        q=prior(self,*args)
        if q:
            assert q['policy']==mode and 0<=q['trust']<=1
            seen.append(q['windows'])
        return q
    smoke.DOC=DOC/mode
    with patch.object(pg.Window,'__init__',init),patch.object(WalkAssist,'reset',reset),patch.object(WalkAssist,'infer',infer):
        smoke.main(False)
    assert seen==([1]*9 if mode=='t10' else [1]*4+[2]*4+[3]),seen
    print('PASS',mode,seen)

def audit():
    import t11_data as d
    d.check()
    count=0
    for r in d.w.read(d.OUT/'test.json'):
        z=np.load(d.BASE/(r['name']+'.npz'))
        win=d.w.sim.load_window(r['name'],z['box'])
        walls,furn=d.w.sim.scene_boxes(win)
        paths=np.load(d.BASE/(r['name']+'_long.npz'))['paths']
        assert paths.shape==(10,800,2)
        for path in paths:
            assert d.m.hidden(win,[z['s']],path,.36).all()
        points=paths.reshape(-1,2)
        for c,size in walls+furn:
            assert not (abs(points-c)<np.asarray(size)/2+[.225,.12]).all(1).any()
        count+=len(points)
    print('PASS, hidden and clear',count)

if __name__=='__main__':
    if sys.argv[1]=='audit':audit()
    else:run(sys.argv[1])
