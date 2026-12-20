"""Bounded Windows simulator preview with real CSI, actual display and automatic shutdown."""
from pathlib import Path
import sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'slam'))

def main():
    import robot_rx_pygame as app
    import pygame as pg
    from unittest.mock import patch
    drive='--drive-test' in sys.argv
    if drive:sys.argv.remove('--drive-test')
    def scripted_keys():
        from collections import defaultdict
        held=defaultdict(bool)
        if start:
            t=time.perf_counter()-start
            if t<3:held[pg.K_a]=True
            elif t<6:held[pg.K_w]=True
        return held
    output=ROOT/'docs/reports/kiroshi_smooth'
    output.mkdir(parents=True,exist_ok=True)
    draw=app.Window.draw
    start=None
    frames=[]
    first=None
    ready=None
    stopping=False
    def sample(w):
        nonlocal start,first,ready,stopping
        if stopping:return
        now=time.perf_counter()
        if start is None:
            start=now
            print('display',w.pg.display.get_driver(), w.screen.get_size(),w.args.search_model,flush=True)
        draw(w)
        frames.append((now-start,1000*(time.perf_counter()-now)))
        c=w.sim.csi_view()
        if first is None and c['packets']>0:first=now-start
        if ready is None and c['packets']>=400:ready=now-start
        if (ready is not None and now-start>ready+3) or now-start>60 or c['state']=='error':
            stopping=True
            w.pg.image.save(w.screen,str(output/'live.png'))
            t,cpu=np.array(frames).T
            for label,mask in [('motion',t<6),('rest',t>=6)] if drive else []:
                times=t[mask]
                if len(times)>1:
                    print(label,'FPS',round((len(times)-1)/np.ptp(times),1),'p50 p95 p99',np.percentile(np.diff(times)*1000,[50,95,99]),flush=True)
            np.savetxt(output/'timing.csv',frames,delimiter=',',header='wall_seconds,draw_ms')
            print('state',c['state'],'packets',c['packets'],'first packet batch',first,'400 packets',ready,
                  'FPS',round((len(t)-1)/t[-1],1),'frame ms p50 p95 p99',np.percentile(np.diff(t)*1000,[50,95,99]),
                  'draw ms p50 p95',np.percentile(cpu,[50,95]),flush=True)
            w.pg.event.post(w.pg.event.Event(w.pg.QUIT))
    with patch.object(app.Window,'draw',sample):
        if drive:
            with patch.object(pg.key,'get_pressed',scripted_keys):app.main()
        else:app.main()

if __name__=='__main__':main()
