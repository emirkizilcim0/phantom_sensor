"""Check visibility on scheduled LiDAR scans, body clearance and route feasibility."""
import numpy as np
import sys
from t12_data import BASE,OUT,START,N,w,m,d

def audit(part):
    rooms=w.read(OUT/f'{part}.json')
    seen=collision=0
    minimum=np.inf; travel=[]
    for r in rooms:
        name=r['name']
        z=np.load(BASE/f'{name}.npz');a=np.load(BASE/f'{name}_trip.npz')
        win=w.sim.load_window(name,z['box'])
        assert d.digest(win.occ)==r['window_hash']
        p=a['poses'];q=a['paths']
        assert q.shape==(N,2025,2) and np.allclose(p[-1],z['s'])
        legs=np.diff(p,axis=0)
        assert np.allclose(legs@legs.T,np.eye(2),atol=1.e-6)
        travel.extend(np.linalg.norm(q[:,-1]-q[:,399],axis=1))
        v=np.linalg.norm(np.diff(q,axis=1),axis=-1)*100
        assert v.min()>.549 and v.max()<.901
        for a0,b in zip(p,p[1:]):
            leg=m.leg(a0,b,.005)
            minimum=min(minimum,z['clear'][win.to_cell(leg)].min())
        assert minimum>.30
        walls,furn=w.sim.scene_boxes(win)
        points=q.reshape(-1,2)
        bad=np.zeros(len(points),bool)
        for c,size in walls+furn:
            bad|=(np.abs(points-c)<size/2+[.225,.12]).all(1)
        collision+=int(bad.sum())
        # 1 m at 0.4 m/s, 90 degrees at 40 degrees/s and half-second pauses.
        for u in np.arange(0,20.25,1/5.5):
            pos=p[0]+legs[0]*np.clip((u-4)/2.5,0,1)+legs[1]*np.clip((u-13.25)/2.5,0,1)
            yaw=float(a['angle'])+float(a['turn'])*np.pi/2*np.clip((u-11)/2.25,0,1)
            for xy,h in [(pos,yaw),(p[-1],0.)]:
                ranges=w.lc.raycast(win,np.r_[xy,h])[0]
                dirs=w.lc.beam_dirs(h)
                vectors=q[:,int(100*u)]-xy
                proj=vectors@dirs.T
                t=np.clip(proj,.12,ranges)
                dist2=(vectors**2).sum(1)[:,None]-2*proj*t+t*t
                seen+=int((dist2<.36**2).any(1).sum())
    result=dict(rooms=len(rooms),walks=len(travel),visible=seen,intersections=collision,min_route_clearance=float(minimum),
                median_endpoint_displacement=float(np.median(travel)))
    print(part,result,flush=True)
    assert not seen and not collision
    w.save(OUT/f'audit_{part}.json',result)
if __name__=='__main__':
    for part in sys.argv[1:]:audit(part)
