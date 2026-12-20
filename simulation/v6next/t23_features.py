"""Transfer 23 features. Runs the frozen T10..T21 stack on T23 renders under each route and LiDAR mode, and
stores raw Wi-Fi windows for the new encoder. Labels ('target', 'ok', 'connected') are stored separately and
are never part of an inference input.

Routes:  moving = listens [p0@S0, p1@S1, p2@S2];  stay = [p2@S0, p2@S1, p2@S2] (same walk, same final listen).
LiDAR:   final  = only the final-stop scan (early priors uniform, early clearance and scans zero) BEFORE the
                  radio trust gate, so no component sees early map information;
         causal = the scan taken at each stop (deployment-realistic; the stationary robot rescans p2).
Wi-Fi conditions are built by `condition()` from cached per-listen tensors; the frozen stack is re-run on them.

  python -B t23_features.py <split>"""
import sys, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import label
import t21_fit as c
from t21_fit import m, t, s, load
import t23_data as g

OUT, BASE, N, START = g.OUT, g.BASE, g.N, g.START
FEAT = BASE / 'features'
LISTEN = {'moving': [0, 1, 2], 'stay': [3, 4, 2]}
POSE = {'moving': [0, 1, 2], 'stay': [2, 2, 2]}
TIMES = torch.tensor((START + 399) / 100., dtype=torch.float32)
_cache = {}


def stack():
    if not _cache:
        _cache['front'] = t.ev.t.tr.Front().eval()
        _cache['dec'] = t.ts.load_decoder()
        _cache['w19'] = load(m.OUT / 'weights.pt')
        _cache['cfg19'] = t.w.read(m.OUT / 'choice.json')['params']
        _cache['w21'] = load(c.OUT / 'weights.pt')
        _cache['cfg21'] = t.w.read(c.OUT / 'choice.json')['policy']
    return _cache


def heading(trip, route):
    a, turn = float(trip['angle']), float(trip['turn'])
    final = a + turn * np.pi / 2
    return np.array([a, a, final]) if route == 'moving' else np.full(3, final)


def geometry(trip, route):
    """Per-stop geometry in the final-stop frame (world axes): receiver offset, Tx relative to the stop,
    heading, elapsed time to the final label, listen duration, order, motion direction. No distances."""
    p = trip['poses'][POSE[route]]
    tx = trip['tx']
    yaw = heading(trip, route)
    nxt = np.diff(np.vstack([p, p[-1:]]), axis=0)             # displacement to the next stop (0 at the end)
    prev = np.diff(np.vstack([p[:1], p]), axis=0)             # displacement from the previous stop
    elapsed = (START + 399 - 2024) / 100.
    rows = [np.r_[p[k] - p[-1], tx - p[k], np.cos(yaw[k]), np.sin(yaw[k]), elapsed[k] / 16.25, 4.0 / 4,
                  np.eye(3)[k], nxt[k], prev[k]] for k in range(3)]
    return np.stack(rows).astype(np.float32)                   # (3, 15)


def window(raw):
    """Raw amplitude -> encoder input: log amplitude pooled to 25 Hz (100 steps) and its per-listen mean."""
    logs = np.log(raw + 1e-7)
    pooled = logs.reshape(*logs.shape[:-2], 100, 4, 52).mean(-2)
    return pooled.astype(np.float16)


@torch.no_grad()
def t19(z):
    """Frozen T19 (and T21 reorder, T14, T14 map) on a T19-compatible input dict."""
    S = stack()
    x30, warn, experts = s.inputs(z)
    x36 = m.enhance(S['w19'], x30)
    raw = m.predict(S['w19'], 'joint', x36)
    ids, heat = m.rank(raw, S['dec'], S['cfg19'])
    ids21, h21 = c.features(x30)
    assert torch.equal(ids21, ids)
    prob = c.probabilities(S['w21'], h21)
    pick21 = c.reorder(ids, prob, S['cfg21'])
    return dict(x36=x36, raw19=raw, T19=ids, T21=pick21, T14=experts['T14'][0], T14map=s.f.expert(z, 'map')[0][0])


@torch.no_grad()
def build(row):
    name = row['name']
    dst = FEAT / f'{name}.pt'
    if dst.exists():
        return
    S = stack()
    trip = dict(np.load(BASE / f'{name}_trip.npz'))
    radio = dict(np.load(BASE / f'{name}_radio.npz'))
    z0 = dict(np.load(BASE / f'{name}.npz'))
    p = trip['poses']
    assert np.allclose(radio['positions'], p[[0, 1, 2, 2, 2]]) and (radio['last'][:, 0] == START[[0, 1, 2, 0, 1]] + 399).all()
    scans = torch.tensor(np.stack([t.ev.t.tr.t.s.scan(v, name + str(k)) for k, v in enumerate(trip['ranges'])]))
    prior, valid = S['front'].map_features(scans)
    pooled = F.avg_pool2d(scans, 4)
    noise = np.random.default_rng([row['seed'], 0, 121]).standard_normal((3, N, 400, 52), dtype=np.float32)
    scale = .02 * radio['empty'].mean(-1)[:, :, None, None]
    raw = np.abs(radio['clean'] + scale * noise[[0, 1, 2, 0, 1]])          # paired noise across routes
    nobody = np.abs(radio['empty'][:, :, None, :] + scale * noise[[0, 1, 2, 0, 1]])
    assert np.isfinite(raw).all()
    # Labels and metric-only fields.
    labels = {}
    for route in LISTEN:
        labels[route] = torch.tensor(trip['paths'][:, START + 399] - p[POSE[route]][None], dtype=torch.float32)
    ji = np.floor((t.XY + p[2] - z0['origin']) / z0['res']).astype(int)
    j, i = ji.T
    h, l = z0['clear'].shape
    inside = (i >= 0) & (i < h) & (j >= 0) & (j < l)
    ok = inside.copy(); ok[inside] = z0['clear'][i[inside], j[inside]] > .30
    comp, _ = label(z0['clear'] > .30)
    x0, y0 = np.floor((p[2] - z0['origin']) / z0['res']).astype(int)
    conn = inside.copy(); conn[inside] = (comp[i[inside], j[inside]] == comp[y0, x0]) & (comp[y0, x0] > 0)
    out = dict(name=name, kind=str(trip['kind']), seed=row['seed'], labels=labels,
               ok=torch.tensor(ok), connected=torch.tensor(conn),
               wifi=torch.tensor(window(raw)), nobody=torch.tensor(window(nobody)),
               geom={r: torch.tensor(geometry(trip, r)) for r in LISTEN}, z={}, t19={})
    for route in LISTEN:
        tx = torch.tensor(trip['tx'] - p[POSE[route]], dtype=torch.float32)
        for mode in ('final', 'causal'):
            if mode == 'final':
                base = prior.new_full((3, 576), -np.log(576)); base[2] = prior[2]
                val = torch.zeros_like(base); val[2] = valid[2]
                sc = pooled.new_zeros(3, 2, 24, 24); sc[2] = pooled[2]
            else:
                base, val, sc = prior[POSE[route]], valid[POSE[route]], pooled[POSE[route]]
            for wifi, src in (('real', raw), ('nobody', nobody)):
                if wifi == 'nobody' and mode == 'causal':
                    continue
                listens = torch.tensor(src[LISTEN[route]]).flatten(0, 1)            # (3*N, 400, 52)
                adj, feat, _ = S['front'].radio_features(base.repeat_interleave(N, 0), listens, tx.repeat_interleave(N, 0))
                key = f'{route}_{mode}' + ('' if wifi == 'real' else '_nobody')
                def per(v): return v.reshape(3, N, -1).transpose(0, 1).contiguous()
                out['z'][key] = dict(base=base.expand(N, -1, -1).clone(), valid=val.expand(N, -1, -1).clone(),
                                     radio=per(adj), feat=per(feat), tx=tx.expand(N, -1, -1).clone(),
                                     times=TIMES.expand(N, -1).clone(), scan=sc.expand(N, -1, -1, -1, -1).clone())
    # Controlled-comparison invariants: identical final LiDAR and map across routes in the final mode.
    a, b = out['z']['moving_final'], out['z']['stay_final']
    for k in ('base', 'valid', 'scan', 'times'):
        assert torch.equal(a[k], b[k]), k
    assert torch.equal(a['radio'][:, 2], b['radio'][:, 2]) and torch.equal(a['feat'][:, 2], b['feat'][:, 2])
    assert not a['scan'][:, :2].any() and not a['valid'][:, :2].any()
    for key, z in out['z'].items():
        if key.endswith('nobody'):
            continue
        r = t19(z)
        out['t19'][key] = {k: (v.half() if v.is_floating_point() else v) for k, v in r.items() if k != 'raw19'}
        out['t19'][key]['raw19'] = r['raw19'].half()
    torch.save(out, dst)


def load_split(split):
    rows = t.w.read(OUT / f'{split}.json')
    return [torch.load(FEAT / f"{r['name']}.pt", weights_only=False) for r in rows]


if __name__ == '__main__':
    torch.set_num_threads(4)
    FEAT.mkdir(parents=True, exist_ok=True)
    split = sys.argv[1]
    for row in t.w.read(OUT / f'{split}.json'):
        if not (BASE / f"{row['name']}_radio.npz").exists():
            print('missing render', row['name'], flush=True)
            continue
        tic = time.time()
        build(row)
        print(row['name'], round(time.time() - tic, 1), flush=True)
