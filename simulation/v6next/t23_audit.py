"""Transfer 23 Phase 0 implementation audit. Read-only on earlier transfers; writes audit_results.json.
  python -B t23_audit.py static      # NumPy/torch checks on saved data and code paths
  python -B t23_audit.py rerender    # one T20 stationary re-render on CUDA (ledger), decisive pose check
  python -B t23_audit.py artefact    # 50-packet vs 10-packet schedule study on dev buildings"""
import sys, json, hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'slam_out/v6_next/transfer_23'
CACHE = Path('D:/kiroshi_cache/v6_next')
RES = OUT / 'audit_results.json'
norm = lambda a: np.linalg.norm(a, axis=-1)


def record(key, value):
    data = json.loads(RES.read_text()) if RES.exists() else {}
    data[key] = value
    RES.write_text(json.dumps(data, indent=1, default=float))
    print(key, json.dumps(value, default=float)[:600], flush=True)


def rows(i, part):
    return json.loads((ROOT / f'slam_out/v6_next/transfer_{i}/{part}.json').read_text())


def t20_stationary():
    """Allegation: the T20 'stay' route's first listen was rendered at 2*p1-p2 (the line route's first stop)."""
    base = CACHE / 'transfer_20'
    res = dict(buildings=0, stay_pose_err=0., stay_eq_line_first=0, stay_eq_bend_final=0, line_eq_bend_tail=0)
    for part in ('val', 'test'):
        for r in rows(20, part):
            n = r['name']
            a = {k: np.load(base / k / f'{n}_trip.npz') for k in ('bend', 'line', 'stay')}
            x = {k: np.load(base / k / f'{n}_radio.npz')['clean'] for k in ('bend', 'line', 'stay')}
            p = a['bend']['poses']
            res['buildings'] += 1
            res['stay_pose_err'] = max(res['stay_pose_err'], float(abs(a['stay']['poses'] - p[2]).max()))
            res['stay_eq_line_first'] += int(np.array_equal(x['stay'][0], x['line'][0]))
            res['stay_eq_bend_final'] += int(np.array_equal(x['stay'][2], x['bend'][2]))
            res['line_eq_bend_tail'] += int(np.array_equal(x['line'][1:], x['bend'][1:]))
    record('t20_stationary_saved', res)


def t22_checks():
    base = CACHE / 'transfer_22'
    res = dict(buildings=0, stay_positions_ok=0, anchors_ok=0, shared_final=0)
    for part in ('val', 'test'):
        for r in rows(22, part):
            n = r['name']
            a = np.load(base / 'bend' / f'{n}_trip.npz')
            x, y = np.load(base / 'bend' / f'{n}_radio.npz'), np.load(base / 'stay' / f'{n}_radio.npz')
            res['buildings'] += 1
            res['stay_positions_ok'] += int((y['positions'] == a['poses'][-1]).all() and np.array_equal(x['positions'], a['poses']))
            res['anchors_ok'] += int(x['anchors'][-1] == 399 and np.array_equal(x['anchors'], y['anchors']))
            res['shared_final'] += int(np.array_equal(x['clean'][2], y['clean'][2]))
    record('t22_stationary_and_timing', res)


def label_lead():
    """Default 50-packet schedule: body frozen at START+350 for the last segment; label at START+399."""
    START = np.array([0, 700, 1625])
    out = {}
    for i, part in [(19, 'test'), (21, 'test'), (12, 'train')]:
        base = CACHE / f'transfer_{i}'
        lead = []
        for r in rows(i, part):
            q = np.load(base / f"{r['name']}_trip.npz")['paths']
            lead.append(norm(q[:, START + 399] - q[:, START + 350]))
        lead = np.concatenate(lead)
        out[f'T{i}_{part}'] = dict(walk_stops=lead.size, median_m=float(np.median(lead)), p90_m=float(np.percentile(lead, 90)),
                                   final_median_m=float(np.median(lead[:, 2])))
    record('label_lead_default_schedule', out)


def t23_checks():
    import t23_features  # noqa: F401  (import order, see artefact())
    import t23_data as g
    START = g.START
    res = {}
    seen = {}
    for split in ('dev', 'train', 'val', 'test', 'matched'):
        path = OUT / f'{split}.json'
        if not path.exists():
            continue
        rs = json.loads(path.read_text())
        for r in rs:
            for k in ('seed', 'digest', 'window_hash'):
                assert r[k] not in seen, (split, r['name'], k, seen.get(r[k]))
                seen[r[k]] = split
        n_ok = n_r = 0
        for r in rs:
            f = g.BASE / f"{r['name']}_radio.npz"
            if not f.exists():
                continue
            x = np.load(f); a = np.load(g.BASE / f"{r['name']}_trip.npz")
            n_r += 1
            ok = np.allclose(x['positions'], a['poses'][[0, 1, 2, 2, 2]])
            ok &= (x['last'] == np.array([[j * 2025 + START[k] + 399 for j in range(8)] for k in (0, 1, 2, 0, 1)])).all()
            # walk index j*2025 + START[k] + 399 of the concatenated worker walk is paths[j, START[k]+399]
            walk = a['paths'].reshape(-1, 2)
            ok &= all(np.array_equal(walk[j * 2025 + START[k] + 399], a['paths'][j, START[k] + 399]) for j in range(8) for k in range(3))
            n_ok += int(ok)
        res[split] = dict(buildings=len(rs), rendered=n_r, timing_and_pose_ok=n_ok)
    prior = set()
    for folder in sorted((ROOT / 'slam_out/v6_next').glob('transfer_*')):
        if folder.name == 'transfer_23':
            continue
        for p in folder.glob('*.json'):
            try:
                d = json.loads(p.read_text())
            except Exception:
                continue
            if isinstance(d, list):
                prior.update(v for r in d if isinstance(r, dict) for v in (r.get('seed'), r.get('digest'), r.get('window_hash')) if v)
    res['overlap_with_earlier_manifests'] = len(prior.intersection(seen))
    record('t23_manifest_timing', res)


def checkpoints():
    import torch
    import t21_fit as c
    from t21_fit import m, t
    m.verify()
    assert m.hashes() == t.w.read(m.OUT / 'lock.json')
    assert c.lock() == t.w.read(c.OUT / 'lock.json')
    files = sorted({str(p) for i in (10, 11, 12, 14, 15, 17, 18, 19, 21) for p in (ROOT / f'slam_out/v6_next/transfer_{i}').glob('*.pt')})
    record('checkpoints', dict(t19_lock_verified=True, t21_lock_verified=True,
                               sha256={Path(f).parent.name + '/' + Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:16] for f in files}))


def orientation():
    """Grid/scan/coordinate agreement on a T23 dev building, using the cached causal moving features."""
    import torch
    import t23_features as tf
    from t21_fit import t, s
    import torch.nn.functional as F
    feats = tf.FEAT / 'W9_20001.pt'
    d = torch.load(feats, weights_only=False)
    trip = np.load(tf.BASE / 'W9_20001_trip.npz'); z0 = np.load(tf.BASE / 'W9_20001.npz')
    XY = t.XY
    # 1. scan channel vs true occupancy at GRID points of the final stop (orientation candidates).
    from t21_fit import t as tt
    win_occ = ~(z0['clear'] > 0.05)
    def occ_at(pts):
        ij = np.floor((pts - z0['origin']) / z0['res']).astype(int)
        j, i = ij.T
        inside = (i >= 0) & (i < win_occ.shape[0]) & (j >= 0) & (j < win_occ.shape[1])
        o = np.zeros(len(pts)); o[inside] = win_occ[i[inside], j[inside]]
        return o
    scan = d['z']['moving_causal']['scan'][0, 2].numpy()       # (2,24,24) final-stop scan, pooled
    ch = scan.reshape(2, -1)
    truth = occ_at(XY + trip['poses'][2])
    cands = {'as_is': truth, 'flip_x': truth.reshape(24, 24)[:, ::-1].ravel(), 'flip_y': truth.reshape(24, 24)[::-1].ravel(),
             'transpose': truth.reshape(24, 24).T.ravel()}
    corr = {k: [float(np.corrcoef(c_, v)[0, 1]) for c_ in ch] for k, v in cands.items()}
    # 2. early-stop scans registered into the final frame by T17 align(): agreement with the final scan.
    z = d['z']['moving_causal']
    coords = t.GRID.reshape(1, 1, 24, 24, 2) + (z['tx'][:1] - z['tx'][:1, -1:])[:, :, None, None]
    def align(v, sgn):
        cc = t.GRID.reshape(1, 1, 24, 24, 2) + sgn * (z['tx'][:1] - z['tx'][:1, -1:])[:, :, None, None]
        return F.grid_sample(v[:1].flatten(0, 1), cc.flatten(0, 1) / 6.9, align_corners=True).reshape(3, 2, 576)
    reg = {}
    for sgn in (1, -1):
        a = align(z['scan'], sgn)
        reg['sign_%+d' % sgn] = [float(np.corrcoef(a[k, 0], a[2, 0])[0, 1]) for k in (0, 1)]
    # 3. Tx offsets are Tx minus each stop in world axes.
    txok = bool(np.allclose(z['tx'][0].numpy(), trip['tx'] - trip['poses'], atol=1e-5))
    record('orientation', dict(scan_vs_occupancy_corr=corr, early_scan_registration_corr=reg, tx_offsets_ok=txok,
                               grid_layout='XY[i*24+j]=(AXIS[j],AXIS[i]): columns=x, rows=y'))


def trust_isolation():
    """The radio trust gate receives the stop prior; the final LiDAR mode must feed a uniform early prior."""
    import torch
    import t23_features as tf
    d = torch.load(tf.FEAT / 'W9_20001.pt', weights_only=False)
    a, b = d['z']['moving_final'], d['z']['moving_causal']
    uni = bool((a['base'][:, :2] == a['base'][0, 0, 0]).all() and abs(float(a['base'][0, 0, 0]) + np.log(576)) < 1e-5)
    differs = float((a['radio'][:, :2] - b['radio'][:, :2]).abs().mean())
    same_final = bool(torch.equal(a['radio'][:, 2], b['radio'][:, 2]))
    record('trust_isolation', dict(early_prior_uniform_in_final_mode=uni, early_radio_changes_with_prior=differs,
                                   final_radio_identical=same_final, early_scan_zero=bool(not a['scan'][:, :2].any())))


def artefact():
    """50-packet segments (T22 schedule) vs 10-packet segments on dev buildings (moving listens)."""
    import torch
    import t23_features as tf          # must precede t23_data: t9_search binds its checkpoint folder at import
    import t23_data as g
    rs = json.loads((OUT / 'dev.json').read_text())
    S = tf.stack()
    out = dict(buildings=[], rel_diff_first350=[], rel_diff_last50=[], jump_ratio_std=[], jump_ratio_fine=[],
               feat_rel_diff=[], first_pick_changed=0, walks=0, heat_corr=[], first_shift_m=[])
    for r in rs:
        n = r['name']
        if not (g.BASE / f'{n}_fine.npz').exists():
            continue
        a = np.load(g.BASE / f'{n}_radio.npz')['clean'][:3]; b = np.load(g.BASE / f'{n}_fine.npz')['clean']
        out['buildings'].append(n)
        scale = np.abs(a).mean()
        out['rel_diff_first350'].append(float(np.abs(a[:, :, :350] - b[:, :, :350]).mean() / scale))
        out['rel_diff_last50'].append(float(np.abs(a[:, :, 350:] - b[:, :, 350:]).mean() / scale))
        for key, x in (('jump_ratio_std', a), ('jump_ratio_fine', b)):
            dx = np.abs(np.diff(x[:, :, :350], axis=2)).mean((0, 1, 3))          # (349,) step k -> k+1
            bnd = np.arange(49, 349, 50)
            out[key].append(float(dx[bnd].mean() / np.delete(dx, bnd).mean()))
        # Downstream: same noise, same features pipeline, T19 picks under both schedules (final LiDAR mode).
        trip = dict(np.load(g.BASE / f'{n}_trip.npz'))
        noise = np.random.default_rng([r['seed'], 0, 121]).standard_normal((3, 8, 400, 52), dtype=np.float32)
        empty = np.load(g.BASE / f'{n}_radio.npz')['empty'][:3]
        sc = .02 * empty.mean(-1)[:, :, None, None]
        d = torch.load(tf.FEAT / f'{n}.pt', weights_only=False)
        z = d['z']['moving_final']
        tx = z['tx'][0]
        res = {}
        for key, clean in (('std', a), ('fine', b)):
            raw = torch.tensor(np.abs(clean + sc * noise)).flatten(0, 1)
            adj, feat, _ = S['front'].radio_features(z['base'][0].repeat_interleave(8, 0), raw, tx.repeat_interleave(8, 0))
            zz = dict(z, radio=adj.reshape(3, 8, -1).transpose(0, 1), feat=feat.reshape(3, 8, -1).transpose(0, 1))
            res[key] = (tf.t19(zz), zz['feat'])
        out['feat_rel_diff'].append(float((res['std'][1] - res['fine'][1]).abs().mean() / res['fine'][1].abs().mean()))
        i1, i2 = res['std'][0]['T19'][:, 0], res['fine'][0]['T19'][:, 0]
        out['first_pick_changed'] += int((i1 != i2).sum()); out['walks'] += len(i1)
        from t21_fit import t
        out['first_shift_m'] += (t.GRID[i1] - t.GRID[i2]).norm(dim=-1).tolist()
        p1, p2 = res['std'][0]['raw19'][0].float().softmax(1), res['fine'][0]['raw19'][0].float().softmax(1)
        out['heat_corr'] += [float(np.corrcoef(u, v)[0, 1]) for u, v in zip(p1.numpy(), p2.numpy())]
    # Learned discriminability of the coarse schedule from the encoder's view (25 Hz log amplitude).
    X, Y, G = [], [], []
    for gi, n in enumerate(out['buildings']):
        for key, lab in (('radio', 0), ('fine', 1)):
            c = np.load(g.BASE / f'{n}_{key}.npz')['clean'][:3]
            noise = np.random.default_rng([gi, lab, 5]).standard_normal(c.shape, dtype=np.float32)
            e = np.load(g.BASE / f'{n}_radio.npz')['empty'][:3]
            raw = np.abs(c + .02 * e.mean(-1)[:, :, None, None] * noise)
            w = tf.window(raw).astype(np.float32).reshape(-1, 100, 52)
            dw = np.abs(np.diff(w, axis=1)).mean(-1)                      # (24, 99) step energy
            X.append(np.c_[dw[:, :87].reshape(len(dw), -1)]); Y += [lab] * len(dw); G += [gi] * len(dw)
    X = np.concatenate(X); Y = np.array(Y); G = np.array(G)
    from sklearn.linear_model import LogisticRegression
    acc = []
    for gi in np.unique(G):
        tr, te = G != gi, G == gi
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        clf = LogisticRegression(C=0.5, max_iter=2000).fit((X[tr] - mu) / sd, Y[tr])
        acc.append(float(clf.score((X[te] - mu) / sd, Y[te])))
    out['discriminator_leave_building_out_acc'] = acc
    out['first_shift_m'] = dict(median=float(np.median(out['first_shift_m'])), p90=float(np.percentile(out['first_shift_m'], 90)))
    out['heat_corr'] = dict(median=float(np.median(out['heat_corr'])), min=float(np.min(out['heat_corr'])))
    record('schedule_artefact', out)


def rerender():
    """Re-render the first T20 test building's stationary first listen at p2 and at 2*p1-p2 (CUDA, default schedule)."""
    import t20_data as T
    import robot_rx_interactive as live
    import t8p2_render as h
    import t23_ledger as L
    r = rows(20, 'test')[0]; n = r['name']
    a = np.load(T.BASE / 'bend' / f'{n}_trip.npz'); z = np.load(T.BASE / f'{n}.npz')
    T.w.sim.AREA_DIR = T.BASE / 'areas'
    p = a['poses']
    START = T.d.START
    jobs = [(xy, int(j * 2025 + START[0]), 8, f'{tag}_{j}') for tag, xy in (('p2', p[2]), ('line', 2 * p[1] - p[2])) for j in range(8)]
    drv = h.Driver(jobs)
    with L.gpu('audit T20 stationary re-render', 120):
        np.random.default_rng = h.ZeroNoise
        try:
            live.csi_worker(drv, n, z['box'], [*a['tx'], T.w.sim.TX_HEIGHT], 200000, 5, [a['paths'].reshape(-1, 2)] * 4)
        finally:
            np.random.default_rng = h._real
    new = {tag: np.stack([drv.out[f'{tag}_{j}'] for j in range(8)]) for tag in ('p2', 'line')}
    saved = {k: np.load(T.BASE / k / f'{n}_radio.npz')['clean'][0] for k in ('stay', 'line')}
    rel = lambda u, v: float(np.abs(u - v).max() / np.abs(v).max())
    record('t20_stationary_rerender', dict(building=n, stay_vs_render_at_p2=rel(new['p2'], saved['stay']),
           stay_vs_render_at_line_start=rel(new['line'], saved['stay']), line_vs_render_at_line_start=rel(new['line'], saved['line'])))


if __name__ == '__main__':
    import torch
    torch.set_num_threads(2)
    what = sys.argv[1]
    if what == 'static':
        t20_stationary(); t22_checks(); label_lead(); t23_checks(); checkpoints()
    elif what == 'features':
        orientation(); trust_isolation()
    elif what == 'rerender':
        rerender()
    elif what == 'artefact':
        artefact()
