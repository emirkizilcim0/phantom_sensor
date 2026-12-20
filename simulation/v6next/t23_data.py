"""Transfer 23 dataset. Ordinary and matched-distance hidden walks, each replayed on a moving L route and an
equal-time stationary route at the final stop, with the corrected packet schedule (last packet = label sample).

  python -B t23_data.py plan <split>            # choose buildings, walks, audit (CPU, NumPy only)
  python -B t23_data.py render <split> [minutes] # resumable CUDA renders, one process, GPU ledger
  python -B t23_data.py fine <split> [minutes]   # artefact study: 10-packet segments on the moving route

Splits: dev (artefact study), train, val, test (ordinary), matched (challenge). Seeds are disjoint from every
earlier manifest (checked against seed, building hash and window hash)."""
import sys, os, subprocess, time, json, hashlib
from multiprocessing import Pool
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import t12_data as d
from t12_data import w, m

OUT = d.OUT.parent / 'transfer_23'
BASE = Path('D:/kiroshi_cache/v6_next/transfer_23')
d.BASE = d.d.BASE = BASE
d.d.AREA = w.sim.AREA_DIR = BASE / 'areas'
START = d.START                               # listen starts 0, 7.00, 16.25 s; label at START+399
N = 8
# split: (first index, buildings, kind rule). kind 'mix' => every third building is matched-distance.
SPLIT = {'dev': (20001, 4, 'mix'), 'train': (21001, 64, 'mix'), 'val': (22001, 16, 'mix'),
         'test': (23001, 48, 'ordinary'), 'matched': (24001, 24, 'matched')}
# Renders must use the CUDA variant: LLVM renders of the same jobs differ strongly (IMPLEMENTATION_AUDIT.md),
# and every frozen upstream model was trained on CUDA renders.
assert os.environ.get('KIROSHI_MI_CPU') != '1', 'T23 renders use CUDA only'
SCHEDULE = (50,) * 7 + (10,) * 4 + (9, 1)     # T22 opt-in schedule; last packet placed at the label sample
FINE = (10,) * 39 + (9, 1)                    # artefact study only
assert sum(SCHEDULE) == sum(FINE) == 400
norm = lambda a: np.linalg.norm(a, axis=-1)


def kind_of(split, j):
    rule = SPLIT[split][2]
    return rule if rule != 'mix' else ('matched' if j % 3 == 2 else 'ordinary')


def robot(p, angle, turn, u):
    """Scheduled robot pose at time u (s): 1 m legs at 0.4 m/s, 90 degree turn at 40 deg/s."""
    legs = np.diff(p, axis=0)
    pos = p[0] + legs[0] * np.clip((u - 4) / 2.5, 0, 1) + legs[1] * np.clip((u - 13.25) / 2.5, 0, 1)
    yaw = angle + turn * np.pi / 2 * np.clip((u - 11) / 2.25, 0, 1)
    return pos, yaw


def visible(win, p, angle, turn, q, beams):
    """Count samples at scheduled 5.5 Hz scans (moving and stationary robots) where a beam meets the body."""
    seen = 0
    for u in np.arange(0, 20.25, 1 / 5.5):
        for xy, h in [robot(p, angle, turn, u), (p[-1], 0.)]:
            ranges, dirs = beams(*xy, h)
            delta = q[:, int(u * 100)] - xy
            proj = delta @ dirs.T
            t = np.clip(proj, .12, ranges)
            seen += int(((delta ** 2).sum(1)[:, None] - 2 * proj * t + t * t < .36 ** 2).any(1).sum())
    return seen


def beam_cache(win):
    @lru_cache(None)
    def beams(x, y, h):
        return w.lc.raycast(win, np.array([x, y, h]))[0], w.lc.beam_dirs(h)
    return beams


def collisions(win, q):
    pts = q.reshape(-1, 2)
    bad = np.zeros(len(pts), bool)
    for boxes in w.sim.scene_boxes(win):
        for c, size in boxes:
            bad |= (abs(pts - c) < size / 2 + [.225, .12]).all(1)
    return int(bad.sum())


def aligned(q, end, tx):
    """Pairs (2i, 2i+1): opposite sides of the final stop, both range gaps <=0.5 m on each of the last 50 samples."""
    a = q[:, -50:] - end
    b = q[:, -50:] - tx
    gap = lambda v: abs(norm(v[::2]) - norm(v[1::2]))
    return ((a[::2] * a[1::2]).sum(-1) <= 0) & (gap(a) <= .5) & (gap(b) <= .5)


def ordinary_walks(win, mask, pos, rng):
    paths = []
    for _ in range(200):
        q = m.walk_long(mask, win, rng, pos, 21)
        if q is None:
            continue
        q = q[:2025]
        if any(norm(q[-1] - a[-1]) < .85 for a in paths):
            continue
        paths.append(q)
        if len(paths) == N:
            return np.stack(paths)


def matched_walks(win, mask, pos, end, tx, rng):
    sample = rng.permutation(pos)[:1600]
    v = sample - end
    ids = cKDTree(np.c_[norm(v), norm(sample - tx)]).query_pairs(.4999, p=np.inf, output_type='ndarray')
    if not len(ids):
        return
    a, b = ids.T
    ids = ids[(v[a] * v[b]).sum(1) < 0]
    paths = []
    for i, j in rng.permutation(ids)[:120]:
        if paths and norm(sample[[i, j], None] - np.array([p[-1] for p in paths])).min() < .55:
            continue
        pair = []
        for k in rng.permutation([i, j]):
            q = m.walk_long(mask, win, rng, sample[[k]], 21)       # generated backwards from the endpoint
            if q is None:
                break
            pair.append(q[:2025][::-1])
        if len(pair) == 2 and aligned(np.stack(pair), end, tx).all():
            paths.extend(pair)
        if len(paths) == N:
            return np.stack(paths)


def candidate(args):
    i, kind = args
    row = d.d.plan(i)
    if not row:
        return
    name = row['name']
    z = np.load(BASE / f'{name}.npz')
    end, clear = z['s'], z['clear']
    win = w.sim.load_window(name, z['box'])
    rng = np.random.default_rng(i + 23000)
    loc = np.argwhere(clear > .45)
    pos = win.origin + (loc[:, ::-1] + .5) * win.res
    ok = norm(pos - end) < 6.25
    beams = beam_cache(win)
    for angle in rng.permutation(8) * np.pi / 4:
        u = np.array([np.cos(angle), np.sin(angle)])
        for sign in rng.permutation([-1, 1]):
            v = sign * np.array([-u[1], u[0]])
            p = np.stack([end - u - v, end - v, end])
            motion = np.vstack([m.leg(a, b, .005) for a, b in [(p[0], p[1]), (p[1], end)]])
            if not m.ok_pts(win, clear, motion, .34).all():
                continue
            check = np.vstack([np.linspace(a, b, 11) for a, b in [(p[0], p[1]), (p[1], end)]])
            sel = d.hidden(win, check, pos[ok], .47)
            if sel.sum() < (200 if kind == 'matched' else 600):
                continue
            mask = np.zeros_like(clear, bool)
            mask[tuple(loc[ok][sel].T)] = True
            for tx in rng.permutation(z['tx']):
                if norm(motion - tx).min() < .5:
                    continue
                q = (matched_walks(win, mask, pos[ok][sel], end, tx, rng) if kind == 'matched'
                     else ordinary_walks(win, mask, pos[ok][sel], rng))
                if q is None:
                    continue
                speed = norm(np.diff(q, axis=1)) * 100
                if speed.min() <= .549 or speed.max() >= .901 or collisions(win, q):
                    continue
                if visible(win, p, angle, sign, q, beams):
                    continue
                ranges = np.stack([w.lc.raycast(win, np.r_[s, 0.])[0] for s in p])
                d.d.save(BASE / f'{name}_trip.npz', poses=p, paths=q, ranges=ranges, tx=tx, turn=sign,
                         angle=angle, kind=kind)
                return dict(row, kind=kind)


def seen_ids():
    seen = set()
    for folder in sorted(OUT.parent.glob('transfer_*')):
        if folder == OUT:
            continue
        for path in folder.glob('*.json'):
            try:
                rows = w.read(path)
            except Exception:
                continue
            if isinstance(rows, list):
                for r in rows:
                    if isinstance(r, dict) and 'seed' in r:
                        seen.update([r['seed'], r.get('digest'), r.get('window_hash')])
    seen.discard(None)
    return seen


def audit(row):
    """Independent re-check of every saved trip (geometry, timing, visibility, collisions, speeds)."""
    name = row['name']
    z = np.load(BASE / f'{name}.npz')
    a = np.load(BASE / f'{name}_trip.npz')
    win = w.sim.load_window(name, z['box'])
    assert d.d.digest(win.occ) == row['window_hash']
    p, q, tx = a['poses'], a['paths'], a['tx']
    legs = np.diff(p, axis=0)
    assert q.shape == (N, 2025, 2) and np.allclose(p[-1], z['s'])
    assert np.allclose(norm(legs), 1) and abs(legs[0] @ legs[1]) < 1e-9
    assert m.ok_pts(win, z['clear'], np.vstack([m.leg(x, y, .005) for x, y in zip(p, p[1:])]), .30).all()
    speed = norm(np.diff(q, axis=1)) * 100
    assert speed.min() > .549 and speed.max() < .901
    assert collisions(win, q) == 0
    assert visible(win, p, float(a['angle']), float(a['turn']), q, beam_cache(win)) == 0
    if str(a['kind']) == 'matched':
        assert aligned(q, p[-1], tx).all()
    return dict(name=name, kind=str(a['kind']), end_range=norm(q[:, -1] - p[-1]).tolist(),
                tx_range=float(norm(tx - p[-1])), tx_end=norm(q[:, -1] - tx).tolist())


def plan(split):
    OUT.mkdir(parents=True, exist_ok=True)
    d.d.AREA.mkdir(parents=True, exist_ok=True)
    path = OUT / f'{split}.json'
    if not path.exists():
        if split in ('test', 'matched'):
            assert (OUT / 'FROZEN_RULES.md').exists(), 'freeze rules before generating fresh test buildings'
        seen = seen_ids()
        for other in SPLIT:
            if (OUT / f'{other}.json').exists():
                for r in w.read(OUT / f'{other}.json'):
                    seen.update([r['seed'], r['digest'], r['window_hash']])
        start, n, _ = SPLIT[split]
        rows = []
        jobs = []
        # Assign kinds by acceptance order: try both kinds for 'mix' so the ratio is exact.
        need = {k: sum(kind_of(split, j) == k for j in range(n)) for k in ('ordinary', 'matched')}
        for j in range(start, start + 8 * n):
            jobs.append((j, 'matched' if need['matched'] and (j - start) % 3 == 2 else
                         ('ordinary' if need['ordinary'] else 'matched')))
        with Pool(5) as pool:
            for r in pool.imap(candidate, jobs):
                if not r or need[r['kind']] == 0:
                    continue
                ids = [r['seed'], r['digest'], r['window_hash']]
                if seen.intersection(ids):
                    continue
                seen.update(ids)
                need[r['kind']] -= 1
                rows.append(r)
                print(len(rows), r['name'], r['kind'], flush=True)
                if len(rows) == n:
                    break
        assert len(rows) == n, (len(rows), need)
        w.save(path, rows)
    rows = w.read(path)
    with Pool(4) as pool:
        stats = pool.map(audit, rows)
    out = OUT / f'audit_{split}.json'
    if out.exists():
        out.unlink()
    w.save(out, dict(buildings=len(rows), walks=N * len(rows), visible=0, intersections=0,
                     kinds={k: sum(s['kind'] == k for s in stats) for k in ('ordinary', 'matched')},
                     end_range=np.percentile(sum([s['end_range'] for s in stats], []), [5, 50, 95]).tolist(),
                     tx_range=np.percentile([s['tx_range'] for s in stats], [5, 50, 95]).tolist()))
    print(split, 'audited', len(rows), flush=True)


# ---------------------------------------------------------------------------------------------- rendering
# Five listens per walk: moving [p0@S0, p1@S1, p2@S2] and stationary [p2@S0, p2@S1] (+ shared final p2@S2).
JOBS = [(0, 0), (1, 1), (2, 2), (2, 0), (2, 1)]         # (pose index, listen index)
MOVING, STAY = [0, 1, 2], [3, 4, 2]


def render(row, schedule=SCHEDULE, tag='radio', jobs=JOBS):
    import robot_rx_interactive as live
    import t8p2_render as h
    name = row['name']
    dst = BASE / f'{name}_{tag}.npz'
    if dst.exists():
        return False
    a = np.load(BASE / f'{name}_trip.npz')
    z = np.load(BASE / f'{name}.npz')
    p = a['poses']
    queue = [(p[s], int(j * 2025 + START[k]), len(schedule), f'{n}_{j}') for n, (s, k) in enumerate(jobs) for j in range(N)]
    placed = {}

    class AuditDriver(h.Driver):
        def send(self, msg):
            if msg[0] == 'seg':
                n = len(self.segs)
                assert msg[3] == self.cur[1] + sum(schedule[:n]) and msg[2].shape == (schedule[n], 52)
                placed.setdefault(self.cur[3], []).append(msg[3])
            super().send(msg)

        def recv(self):
            if self.cur is not None:
                self.out[self.cur[3]] = np.concatenate(self.segs)[:400]
            if not self.jobs:
                return None
            self.cur = self.jobs.pop(); self.segs = []
            return ('start', self.cur[0], self.cur[1], [True, False, False, False], self.cur[3])

    driver = AuditDriver(queue)
    np.random.default_rng = h.ZeroNoise
    try:
        live.csi_worker(driver, name, z['box'], [*a['tx'], w.sim.TX_HEIGHT], 200000, 5,
                        [a['paths'].reshape(-1, 2)] * 4, packet_schedule=schedule)
    finally:
        np.random.default_rng = h._real
    keys = [q[-1] for q in queue]
    clean = np.stack([driver.out[k] for k in keys]).reshape(len(jobs), N, 400, 52)
    empty = np.stack([driver.empty[k] for k in keys]).reshape(len(jobs), N, 52)
    last = np.array([placed[k][-1] for k in keys]).reshape(len(jobs), N)
    assert np.isfinite(clean).all() and (empty.mean(-1) > 0).all()
    assert (last == np.array([[j * 2025 + START[k] + 399 for j in range(N)] for _, k in jobs])).all()
    d.d.save(dst, clean=clean.astype(np.float32), empty=empty.astype(np.float32),
             positions=np.stack([p[s] for s, _ in jobs]), listens=np.array([k for _, k in jobs]),
             anchors=np.cumsum(schedule) - np.array(schedule), last=last)
    return True


def lane(split, i, lanes, mode, minutes=None):
    import t23_ledger as L
    rows = w.read(OUT / f'{split}.json')[i::lanes]
    todo = [r for r in rows if not (BASE / f"{r['name']}_{'fine' if mode == 'fine' else 'radio'}.npz").exists()]
    if not todo:
        return
    est = min(len(todo) * (150 if mode == 'fine' else 50), (minutes or 1e9) * 60)
    with L.gpu(f'render {mode} {split} x{len(todo)}', est):
        tic0 = time.time()
        _lane(split, i, todo, mode, tic0, minutes)


def _lane(split, i, rows, mode, tic0, minutes):
    log = OUT / f'render_{split}_{mode}.jsonl'
    for row in rows:
        if minutes and time.time() - tic0 > minutes * 60 - 60:
            print('lane time limit reached', flush=True)
            break
        tic = time.time()
        if mode == 'fine':
            done = render(row, FINE, 'fine', JOBS[:3])
        else:
            done = render(row)
        if done:
            with log.open('a') as f:
                f.write(json.dumps(dict(name=row['name'], lane=i, seconds=round(time.time() - tic, 1),
                                        cpu=os.environ.get('KIROSHI_MI_CPU') == '1')) + '\n')
            print(row['name'], round(time.time() - tic, 1), flush=True)


if __name__ == '__main__':
    cmd, split = sys.argv[1], sys.argv[2]
    if cmd == 'plan':
        plan(split)
    elif cmd in ('render', 'fine'):
        # One CUDA process at a time (no concurrent GPU jobs). Optional minute cap for this call.
        lane(split, 0, 1, cmd, float(sys.argv[3]) if len(sys.argv) > 3 else None)
