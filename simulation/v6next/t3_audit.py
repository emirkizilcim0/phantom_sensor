"""Read-only T2 reproduction and exact occupancy checks. Never evaluate sealed rooms."""
from pathlib import Path
import json
import numpy as np
import gpua_plan as gp
from familiar_plan import wall_clearance
from t2_score import stats,top1,sidew

BASE=Path(__file__).resolve().parents[2]/'slam_out/v6_next'
OUT=BASE/'transfer_03'
OLD=BASE/'transfer_02'
def read(f):
    return json.loads(f.read_text())
def save(f,z):
    with f.open('x') as fp:
        json.dump(z,fp,indent=2)

def check(name,r,p):
    win=gp.sim.load_window(p['area'],p['window'])
    free=gp.free_grid(win)
    route=r['routes']['DIV5']
    xy,wins=gp.timeline([np.asarray(r['stops_world'][k]) for k in route['stops']],10.,np.array(r['frame']['u']),win,free)
    assert np.array_equal(np.array(wins)[:,1:],[[w['k0'],w['k1']] for w in route['windows']])
    pts=np.asarray(r['positions_world'])
    scans=xy[np.arange(0,len(xy),100/5.5).astype(int)]
    seen=gp.visible(win,np.unique(scans,axis=0),pts,.32)
    clear=np.array([wall_clearance(win,x) for x in pts])
    return dict(blocked=np.flatnonzero(~clear).tolist(),visible=np.flatnonzero(seen).tolist(),
                keep=np.flatnonzero(clear&~seen).tolist(),part=r['part'],n=len(pts))

def run():
    OUT.mkdir(exist_ok=True)
    names=read(OLD/'manifest.json')['rooms']
    rooms={**gp.load_rooms(),**read(OLD/'plan_new.json')}
    result={}
    for k in ['DIV5','DIV5cf']:
        for tag in ['csi','nocsi']:
            with np.load(OLD/'predictions'/f'{k}_{tag}.npz') as d:
                t=d['target']
                m=stats(top1(d,tag),t,sidew(t))
                assert abs(m['median']-read(OLD/'scores.json')[k][tag]['median'])<1e-5
                print(k,tag,m['median'],m['within_2'],m['correct_side'])
    for name,r in names.items():
        result[name]=check(name,r,rooms[name])
    for part in ('train','val','test'):
        sub=[v for v in result.values() if v['part']==part]
        print(part,sum(i['n'] for i in sub),{k:sum(len(i[k]) for i in sub) for k in ('blocked','visible','keep')})
    save(OUT/'audit_02.json',result)

if __name__=='__main__':
    run()
