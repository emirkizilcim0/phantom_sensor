"""Headless replay of an existing training walk. No GPU or checkpoint writes."""
import time
import numpy as np
import t6_smoke as replay
import robot_rx_interactive as ri

def measure(name, count, fun):
    values=[]
    for _ in range(count):
        start=time.perf_counter()
        fun()
        values.append((time.perf_counter()-start)*1000)
    print(name, 'median / p95 ms', np.round(np.percentile(values,[50,95]),2),flush=True)

def verify_refresh():
    from scan_matching_slam import ScanMatchingSlam
    from scipy import ndimage
    rng=np.random.default_rng(481)
    for sigma in (.05,.13):
        slam=ScanMatchingSlam(sigma=sigma)
        for center in (None,0,600,1199):
            slam.logodds.fill(0)
            if center is not None:
                ij=np.clip(center+rng.integers(-120,121,(2,500)),0,1199)
                slam.logodds[tuple(ij)]=1.
            def reference():
                dist=ndimage.distance_transform_edt(~(slam.logodds>.5))*slam.res
                return np.exp(-.5*(dist/sigma)**2).astype(np.float32)
            slam._refresh_field()
            assert np.array_equal(reference(),slam.field)
            if sigma==.05 and center==600:
                measure('reference 241-cell footprint',12,reference)
                measure('cropped 241-cell footprint',12,slam._refresh_field)
    print('PASS: 8 full vs cropped SLAM fields match exactly',flush=True)

def listening(w):
    w.detail=False
    w.show_truth=True
    w.heading_up=False
    w.draw()
    f=w.sim.fusion
    assert f.funnel==f._funnel(w.sim.out['robot'],~f._blind,np.zeros_like(f._blind))
    measure('listening replay',60,w.draw)
    def redraw():
        w.cached_scene=None
        w.draw()
    measure('full overlay',30,redraw)
    w.ui.action('brightness')
    assert w.chart.day
    w.ui.action('page:People')
    w.draw()
    w.ui.action('move:0')
    w.draw()
    w.ui.action('cancel')
    w.ui.action('brightness')
    w.ui.action('page:Decisions')
    w.draw()

def driving(w):
    w.sim.keys={'a'}
    w.heading_up=True
    measure('drive step',20,lambda:w.sim.step(ri.SCAN_DT))
    def camera():
        w.chart.cache_key=None
        w.cached_scene=None
        w.draw()
    measure('driving redraw',40,camera)
    pt=(241,340)
    assert np.allclose(w.px(w.cached_scene[2](w.ui.world(pt)))[0],pt)
    for mode in ('t10','temporal','mobile','default','t26'):
        w.ui.select(mode)
        w.draw()
        assert w.sim.walk_assist.mode==mode

if __name__=='__main__':
    import sys
    verify_refresh()
    replay.main('--live' in sys.argv, listening, driving)
