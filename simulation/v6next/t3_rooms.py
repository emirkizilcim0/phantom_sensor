"""Generate fresh development test layouts. No sealed data, cache or prior experiment writes."""
import hashlib
from multiprocessing import Pool
import numpy as np
from t3_audit import gp,OUT,save,read,wall_clearance
import t2_plan as T
from simulation import procedural_building as pb

AREAS=OUT/'buildings'
STOPS=['s1','z1','c','z3','s3']


def digest(o):
    return min(hashlib.sha256(np.ascontiguousarray(np.rot90(b,i)).tobytes()).hexdigest()
               for b in (o,o[:,::-1]) for i in range(4))


def create(i):
    # Each worker uses a private area directory. The planner is the historical development planner.
    gp.sim.AREA_DIR=AREAS
    area=f'ProcT3_{i:02d}'
    maps,meta=pb.build(38500+i,v2=False)
    file=AREAS/(area+'.npz')
    if not file.exists():
        np.savez_compressed(file,**maps)
    room=T.plan_new_room(area)
    if not room:return None
    w=gp.sim.load_window(area,room['window'])
    f=gp.free_grid(w)
    s1,c,s3=np.array(room['stops'])
    o,u,v=T.frame(room)
    stations=dict(s1=s1,c=c,s3=s3)
    for key,base in [('z1',s1),('z3',s3)]:
        for offset in (1.,.8,.6,.45,.3):
            choices=[base+sgn*offset*v for sgn in (1,-1) if gp.leg_ok(f,w,base,base+sgn*offset*v)]
            if choices:
                stations[key]=choices[0];break
        if key not in stations:return None
    xy,wins=gp.timeline([stations[k] for k in STOPS],10.,u,w,f)
    if xy is None:return None
    poses=xy[np.arange(0,len(xy),100/5.5).astype(int)]
    loc,audit=gp.sample_positions(room,w,np.unique(poses,axis=0),np.random.default_rng(790000+i))
    to=lambda x: (np.asarray(x)-o)@np.stack([u,v],1)
    if len(loc)<10:return None
    loc=np.asarray([x for x in loc if wall_clearance(w,x) and max(abs(to(x)-[2,0]))<6.90])
    if len(loc)<10:return None
    assert not gp.visible(w,np.unique(poses,axis=0),loc,.32).any()
    windows=[dict(stop=STOPS[a],k0=b,k1=d) for a,b,d in wins]
    mm=T.causal_maps(w,xy,windows,o,u,v,room['name'])
    np.savez_compressed(AREAS/f"maps_{room['name']}.npz",DIV5=mm)
    return dict(plan=room,area=area,seed=38500+i,digest=digest(maps['occ']),n=len(loc),part='new',
                stops_world={k:x.tolist() for k,x in stations.items()},positions_world=loc.tolist(),
                stops={k:to(x).tolist() for k,x in stations.items()},tx=to(room['tx']['robot_side']).tolist(),
                positions=to(loc).tolist(),frame=dict(u=u.tolist(),v=v.tolist(),origin=o.tolist()),
                routes=dict(DIV5=dict(stops=STOPS,windows=windows,mission_s=len(xy)/100)),scans=len(poses))


if __name__=='__main__':
    AREAS.mkdir(parents=True,exist_ok=True)
    # Explicit allow list of development-only comparisons.
    old=set()
    for area in [f'Proc_{i:02d}' for i in range(1,49)]+[f'ProcT2_{i:02d}' for i in range(1,21)]:
        f=gp.sim.AREA_DIR/(area+'.npz')
        if f.is_file():
            with np.load(f) as a:old.add(digest(a['occ']))
    selected={}
    with Pool(4) as pool:
        for i,z in enumerate(pool.imap(create,range(1,41)),1):
            if z is None:continue
            assert z['digest'] not in old
            old.add(z['digest'])
            selected[z['plan']['name']]=z
            print(i,z['n'],len(selected),flush=True)
            if len(selected)==14: break
    assert len(selected)==14
    save(OUT/'new.json',selected)
