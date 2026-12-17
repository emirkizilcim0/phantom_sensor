"""CPU preparation. Limit the study to the ten GPU-B training rooms."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'slam_out/v6_next'
OUT = BASE / 'familiar_01'
CACHE = Path('D:/kiroshi_cache/v6_next/gpub')
RADIUS = .32  # widest patch 0.26 + 0.06 m displacement envelope


def wall_clearance(win, p):
    # Minimum distance to occupied cells (closed squares), including exterior.
    xy = (p - win.origin) / win.res
    h, w = win.floor.shape
    limit = int(np.ceil(RADIUS / win.res)) + 1
    i, j = np.floor(xy).astype(int)
    c, r = np.meshgrid(np.arange(i-limit, i+limit+1), np.arange(j-limit, j+limit+1))
    free = (c>=0) & (r>=0) & (c<w) & (r<h) & win.floor[r.clip(0,h-1), c.clip(0,w-1)].astype(bool)
    d = np.abs(np.stack([c, r], -1) + .5 - xy)
    return np.all(free | (np.linalg.norm(np.maximum(d-.5, 0), axis=-1)*win.res > RADIUS))


def plan():
    import gpua_plan as G
    registry = G.load_rooms()
    rooms = json.loads((BASE/'gpub/runs_done.json').read_text())['info']['train_rooms']
    assert len(rooms) == 10 and set(rooms) == {
        'dev_21','dev_22','dev_17','dev_12','dev_09','proc_15','proc_20','proc_34','proc_44','proc_47'}
    meta = json.loads((BASE/'04_dataset_design/gpub_all_rooms.json').read_text())
    out = {}
    for i, rn in enumerate(rooms):
        r, original = meta[rn], registry[rn]
        win = G.sim.load_window(original['area'], original['window'])
        stops = [np.array(r['stops'][s]) for s in ['s1', 'c', 's3']]
        xy, windows = G.timeline(stops, 10., np.array(r['u']), win, G.free_grid(win))
        scans = xy[np.arange(0, len(xy), 100/5.5).astype(int)]
        p = np.array(r['positions_world'])
        assert p.shape == (32,2)
        with np.load(CACHE/f'room_{rn}.npz') as cache:
            assert list(cache['stop_names'][:3]) == ['s1','c','s3']
            assert np.array_equal(cache['windows'][:3], np.array(windows)[:,1:])
            assert np.allclose(cache['positions'], r['positions_route'], atol=1e-5)
        seen = G.visible(win, np.unique(scans,axis=0), p, RADIUS)
        blocked = np.array([not wall_clearance(win, x) for x in p])
        ok = np.flatnonzero(~(seen | blocked))
        order = np.random.default_rng([161226,i]).permutation(ok)
        print(rn, len(ok), 'visible', seen.sum(), 'clearance', blocked.sum(), flush=True)
        out[rn] = dict(area=r['area'], scans=len(scans), visible=np.flatnonzero(seen).tolist(),
                       blocked=np.flatnonzero(blocked).tolist(), train=order[12:].tolist(),
                       val=order[8:12].tolist(), test=order[:8].tolist())
    if min(len(v['train']) for v in out.values()) < 4:
        raise ValueError('Insufficient positions')
    OUT.mkdir(exist_ok=True)
    with (OUT/'split.json').open('x') as f:
        json.dump(out, f, indent=2)


if __name__ == '__main__':
    plan()
