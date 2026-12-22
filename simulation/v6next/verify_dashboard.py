"""Replay a recorded listen with all four search options and the scene editor."""
import t6_smoke as smoke
import numpy as np
import sys
import time

def main():
    import robot_rx_pygame as pg
    import robot_rx_interactive as ri
    smoke.DOC=smoke.ROOT/'docs/reports/dashboard_2026-12-18'
    draw=pg.Window.draw
    def check(w):
        draw(w)
        if not live:w.pg.image.save(w.screen,str(smoke.DOC/'pygame.png'))
        ui=w.ui
        s=w.sim
        assert set(ui.compare.outputs)=={'mobile','temporal','t10'}
        w.show_truth=True
        w.detail=False
        for mode in ('t10','temporal','mobile','default'):
            ui.select(mode)
            ui.until=0
            draw(w)
            assert s.out['walk']['policy']==s.walk_assist.current['policy']
            if mode=='mobile':
                if not live:w.pg.image.save(w.screen,str(smoke.DOC/'dashboard.png'))
                ui.action('focus')
                ui.until=0
                draw(w)
                assert ui.focus_area>0
                if not live:w.pg.image.save(w.screen,str(smoke.DOC/'focus.png'))
                ui.action('focus')
        ui.action('show')
        assert not ui.truth()
        draw(w)
        ui.action('show')
        w.show_truth=False
        raw=s.walk_assist.raw
        for i in (1,2):
            ui.compare.begin_stop()
            for dt in (0.,.5):
                ui.compare.infer(s.t+i*7+dt,s.out['robot']+[i,0],np.zeros((1,2,96,96),'f'),raw,1.,.5,True)
                assert ui.compare.outputs['mobile']['windows']==i+1
    def editing(w):
        s=w.sim
        ui=w.ui
        assert 'walk' not in s.out
        assert len(ui.compare.stops)==3
        w.show_truth=True
        ui.action('add')
        draw(w)
        for x in range(240,650,35):
            for y in range(200,630,35):
                ui.click((x,y))
                if ui.placement is None:break
            if ui.placement is None:break
        assert s.on_field()==2,ui.note
        s.keys=set()
        s.step(ri.SCAN_DT)
        assert len(s.out['people_truth'])==2 and not ui.compare.stops
        k=int(s.t*100)%len(s.person)
        assert np.linalg.norm(s.walks[0][k]-s.walks[1][k])>=.7
        ui.until=0
        draw(w)
        if not live:w.pg.image.save(w.screen,str(smoke.DOC/'people.png'))
        for mode in ('Still','Breathe'):
            ui.action('cycle:1')
            assert s.behaviors[1]==mode,ui.note
        ui.action('remove:0')
        assert s.mask()==[False,True,False,False]
        if live:
            s.last_drive=-10
            deadline=time.monotonic()+70
            while time.monotonic()<deadline:
                s.step(ri.SCAN_DT)
                assert s.csi['state']!='error',s.csi
                if s.csi['state']=='streaming' and s.csi['packets']>=400:break
                time.sleep(.02)
            assert ui.compare.outputs and s.out['people_truth'][0]['slot']==1
        ui.action('remove:1')
        assert s.on_field()==0
        print('PASS dashboard')
    live='--live' in sys.argv
    smoke.main(live,check,editing)

if __name__=='__main__':main()
