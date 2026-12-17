"""Canonical robot coordinates, grouped partitions and radio cache for transfer 01."""
import json
from pathlib import Path
import numpy as np
from familiar_plan import BASE, CACHE, ROOT, wall_clearance, RADIUS

OUT = BASE/'transfer_01'
NEW = OUT/'paths'
META = json.loads((BASE/'04_dataset_design/gpub_all_rooms.json').read_text())
OLD = json.loads((BASE/'04_dataset_design/gpub_frozen.json').read_text())
FRESH = ['proc_%02d'%i for i in (1,2,5,6,10,11,19,22)]
VAL = ['proc_08','proc_09']
EXTRA = ['proc_13','proc_14','proc_21','proc_25']
PARTS = dict(train=OLD['split']['train'][:10]+EXTRA, val=OLD['split']['val']+VAL,
             fresh=FRESH, repeat=OLD['split']['test'])
STOPS = ['s1','c','s3']
assert set(FRESH+VAL+EXTRA)==set(OLD['split']['train'][10:])
assert len(set(sum(PARTS.values(),[])))==36


def basis(stops):
    a,_,b = np.array(stops,dtype=float)
    f = b-a
    assert np.linalg.norm(f)>1.
    x,y = f/np.linalg.norm(f)
    return np.array([[x,-y],[y,x]])


def audit(rn, registry, G):
    original,r = registry[rn], META[rn]
    assert r['area']==original['area'] and original['area']!='Area_6'
    assert not rn.startswith('proc') or int(rn[-2:])<=48
    win = G.sim.load_window(original['area'],original['window'])
    stops = np.array([r['stops'][s] for s in STOPS])
    origin = stops[1]
    axes = basis(stops)
    assert np.linalg.det(axes)>.9999999
    old_axes = np.column_stack(G.route_frame(r))
    sign = int(np.sign(np.linalg.det(old_axes)))
    rotation = old_axes.T@axes
    xy,windows = G.timeline(stops,10.,np.asarray(r['u']),win,G.free_grid(win))
    scans = xy[np.arange(0,len(xy),100/5.5).astype(int)]
    with np.load(CACHE/f'room_{rn}.npz') as f:
        assert list(f['stop_names'][:3])==STOPS and np.array_equal(f['windows'][:3],np.array(windows)[:,1:])
        world=np.array(r['positions_world'][:len(f['positions'])])
        labels=(world-origin)@axes
        assert np.allclose(f['positions']@rotation,labels,atol=1e-7)
        assert np.allclose(f['stops'][:3]@rotation,(stops-origin)@axes,atol=1e-7)
        assert np.allclose(f['tx']@rotation,(np.asarray(original['tx']['robot_side'])-origin)@axes,atol=1e-7)
        assert np.max(np.abs(origin+labels@axes.T-world))<1e-9
        # A pure row reflection is exact only when the two x axes coincide.
        assert np.allclose(rotation,np.diag([1,sign]),atol=.001)
    visible=G.visible(win,np.unique(scans,axis=0),world,RADIUS)
    blocked=np.array([not wall_clearance(win,p) for p in world])
    keep=np.flatnonzero(~(blocked|visible))
    assert len(keep)>=4
    return dict(area=r['area'], sign=sign, rotation=rotation.tolist(), origin=origin.tolist(),
                axes=axes.tolist(), n=len(world), scans=len(scans), keep=keep.tolist(),
                left=int((labels[keep,1]>0).sum()),blocked=int(blocked.sum()),visible=int(visible.sum()))


def main():
    import gpua_plan as G
    registry = G.load_rooms()
    OUT.mkdir(exist_ok=True)
    groups=set()
    report={}
    for part,names in PARTS.items():
        here=set()
        for rn in names:
            a=audit(rn,registry,G)
            here.add(a['area'])
            report[rn]=a
            print(part,rn,a['sign'],len(a['keep']),a['left'],flush=True)
        assert not groups.intersection(here)
        groups.update(here)
    with (OUT/'split.json').open('x') as f:
        json.dump(dict(parts=PARTS,rooms=report),f,indent=2)


if __name__=='__main__':
    main()
