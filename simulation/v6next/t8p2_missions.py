"""Transfer 08 phase 2: multi-stop missions on development layouts (CPU; simulator geometry for planning/audit only).
    python simulation/v6next/t8p2_missions.py -> D:/kiroshi_cache/v6_next/transfer_08_phase2/missions.npz + manifest"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "slam"), str(ROOT / "simulation"), str(ROOT / "simulation/v6next")]
import t6_walk as w  # noqa: E402

CACHE = Path("D:/kiroshi_cache/v6_next/transfer_08_phase2")
OUT = ROOT / "slam_out/v6_next/transfer_08_phase2"
T = 1900                                  # 19 s at 100 Hz
LISTEN = 400
WIN = dict(A=[(700, 1100), (1100, 1500), (1500, 1900)], B=[(0, 400), (750, 1150), (1500, 1900)])
WIN["C"] = WIN["D"] = WIN["B"]
PER = 4                                   # missions per condition per building
NB = 16


def clear_of(win):
    return distance_transform_edt(np.pad(win.floor & ~win.occ, 1))[1:-1, 1:-1] * win.res


def ok_pts(win, clear, pts, r):
    i, j = win.to_cell(pts)
    good = (i >= 0) & (j >= 0) & (i < clear.shape[0]) & (j < clear.shape[1])
    good[good] = clear[i[good], j[good]] > r
    return good


def leg(a, b, step=.05):
    n = max(2, int(np.ceil(np.linalg.norm(b - a) / step)) + 1)
    return a + (b - a) * np.linspace(0, 1, n)[:, None]


def hidden(win, poses, pts, radius):
    """[n] True if a body circle at pts is hit by no beam of any pose before the static map."""
    seen = np.zeros(len(pts), bool)
    for p in poses:
        ranges = w.lc.raycast(win, np.r_[p, 0.])[0]
        dirs = w.lc.beam_dirs(0.)
        f = p[None] - pts
        b = f @ dirs.T
        disc = b * b - ((f * f).sum(1)[:, None] - radius ** 2)
        t = -b - np.sqrt(disc.clip(0))
        seen |= ((disc > 0) & (t > .12) & (t < ranges[None])).any(1)
    return ~seen


def walk_long(mask, win, rng, starts, nseg=19):
    """t6_walk.walk generalised to nseg 1 s segments (0.55-0.9 m/s), staying inside mask."""
    for _ in range(60):
        p = starts[rng.integers(len(starts))]; direction = rng.uniform(-np.pi, np.pi); path = []
        for _ in range(nseg):
            for k in range(30):
                th = direction + rng.normal(0, .52) if k < 5 else rng.uniform(-np.pi, np.pi)
                u = np.array([np.cos(th), np.sin(th)])
                xy = p + np.arange(101)[:, None] * u * rng.uniform(.0055, .009)
                i, l = win.to_cell(xy)
                if i.min() >= 0 and l.min() >= 0 and i.max() < len(mask) and l.max() < mask.shape[1] and mask[i, l].all():
                    path.append(xy[:-1]); p = xy[-1]; direction = th; break
            else:
                break
        if len(path) == nseg:
            return np.concatenate(path)


def plan_room(meta):
    w.sim.AREA_DIR = w.AREAS
    name = meta["name"]
    z = np.load(w.OUT / (name + ".npz"))
    win = w.sim.load_window(name, meta["window"])
    clear = clear_of(win)
    s0 = z["robot"]
    rng = np.random.default_rng(meta["seed"] + 8200)
    best = None
    for a in rng.permutation(16) * np.pi / 8:
        u = np.array([np.cos(a), np.sin(a)])
        for sv in (1, -1):
            v = sv * np.array([-u[1], u[0]])
            s1, s2, s3 = s0 + u, s0 + 2 * u, s0 + u + v
            path = np.concatenate([leg(s0, s1), leg(s1, s2), leg(s1, s3)])
            if not ok_pts(win, clear, path, .30).all():
                continue
            best = (u, v, s1, s2, s3); break
        if best:
            break
    if best is None:
        return name, None, "no navigable C and D stops"
    u, v, s1, s2, s3 = best
    poses = np.concatenate([leg(s0, s1, .1), leg(s1, s2, .1), leg(s1, s3, .1)])
    loc = np.argwhere(clear > .425)
    pos = win.origin + (loc[:, ::-1] + .5) * win.res
    dist = np.linalg.norm(pos - s0, axis=1)
    sel = (dist > 1.2) & (dist < 6.3)
    pos, loc = pos[sel], loc[sel]
    hid = hidden(win, poses, pos, .42)
    if hid.sum() < 300:
        return name, None, f"hidden region too small ({int(hid.sum())} cells)"
    mask = np.zeros_like(clear, bool); mask[tuple(loc[hid].T)] = True
    starts = pos[hid]
    trajs, cond, targets = [], [], []
    for c in range(3):
        got = []
        for _ in range(400):
            if len(got) == PER:
                break
            if c == 2:
                q = walk_long(mask, win, rng, starts)
                if q is None:
                    continue
            else:
                p = starts[rng.integers(len(starts))]
                t = np.arange(T) / 100.
                if c == 0:
                    f = rng.uniform(.18, .35); d = rng.normal(size=2); d /= np.linalg.norm(d)
                    q = p + (.004 * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.3)))[:, None] * d
                else:
                    off = np.zeros((T, 2))
                    for ax in range(2):
                        for _k in range(2):
                            off[:, ax] += rng.uniform(.08, .15) * np.sin(2 * np.pi * rng.uniform(.03, .1) * t + rng.uniform(0, 6.3))
                    r = np.linalg.norm(off, axis=1, keepdims=True); off *= np.minimum(1, .4 / np.maximum(r, 1e-9))
                    if (np.linalg.norm(np.diff(off, axis=0), axis=1) * 100).max() > .15:
                        continue
                    q = p + off
                i, l = win.to_cell(q)
                if not (i.min() >= 0 and l.min() >= 0 and i.max() < len(mask) and l.max() < mask.shape[1] and mask[i, l].all()):
                    continue
            if any(np.linalg.norm(q[-1] - g) < 1. for g in got):
                continue
            if not hidden(win, poses, q[::10], .36).all():      # every 0.1 s, every pose of every design
                continue
            got.append(q[-1]); trajs.append(q); cond.append(c)
        if len(got) < PER:
            return name, None, f"condition {c}: only {len(got)} missions"
    return name, dict(name=name, s0=s0, u=u, v=v, stops=dict(B=[s0] * 3, A=[s0] * 3, C=[s0, s1, s2], D=[s0, s1, s3]),
                      tx=z["tx"], traj=np.array(trajs), cond=np.array(cond), window=meta["window"], seed=meta["seed"], digest=meta["digest"]), "ok"


def main():
    CACHE.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    rooms = [m for m in w.read(w.OUT / "rooms.json") if m["part"] in ("train", "val")]
    with Pool(4) as p:
        res = p.map(plan_room, rooms)
    log = {n: why for n, r, why in res}
    keep = [r for n, r, why in res if r is not None][:NB]
    assert len(keep) == NB, (len(keep), log)
    np.save(CACHE / "missions.npy", np.array(keep, dtype=object), allow_pickle=True)
    (OUT / "missions.json").write_text(json.dumps(dict(selected=[r["name"] for r in keep], log=log, per_condition=PER,
                                                       windows=WIN, speeds_walk="0.55-0.9 m/s", note="first 16 feasible dev layouts"), indent=1))
    print("selected", [r["name"] for r in keep]); print({k: v for k, v in log.items() if v != "ok"})





def extend_room(args):
    """R2: 8 more walking missions (indices 12-19) per selected building; targets >= 1 m from all others."""
    r, meta = args
    w.sim.AREA_DIR = w.AREAS
    win = w.sim.load_window(r["name"], meta["window"])
    clear = clear_of(win)
    s0 = r["s0"]; rng = np.random.default_rng(meta["seed"] + 8300)
    st = r["stops"]
    poses = np.concatenate([leg(s0, st["C"][1], .1), leg(st["C"][1], st["C"][2], .1), leg(st["C"][1], st["D"][2], .1)])
    loc = np.argwhere(clear > .425); pos = win.origin + (loc[:, ::-1] + .5) * win.res
    dist = np.linalg.norm(pos - s0, axis=1); sel = (dist > 1.2) & (dist < 6.3); pos, loc = pos[sel], loc[sel]
    hid = hidden(win, poses, pos, .42)
    mask = np.zeros_like(clear, bool); mask[tuple(loc[hid].T)] = True
    got = [q[-1] for q in r["traj"]]; new = []
    for _ in range(600):
        if len(new) == 8:
            break
        q = walk_long(mask, win, rng, pos[hid])
        if q is None or any(np.linalg.norm(q[-1] - g) < 1. for g in got):
            continue
        if not hidden(win, poses, q[::10], .36).all():
            continue
        new.append(q); got.append(q[-1])
    r = dict(r); r["traj"] = np.concatenate([r["traj"], np.array(new)]) if new else r["traj"]
    r["cond"] = np.concatenate([r["cond"], np.full(len(new), 2)])
    return r, len(new)


def extend():
    rooms = {m["name"]: m for m in w.read(w.OUT / "rooms.json")}
    M = list(np.load(CACHE / "missions.npy", allow_pickle=True))
    with Pool(4) as p:
        res = p.map(extend_room, [(r, rooms[r["name"]]) for r in M])
    np.save(CACHE / "missions_v2.npy", np.array([r for r, _ in res], dtype=object), allow_pickle=True)
    (OUT / "missions_extension.json").write_text(json.dumps({r["name"]: n for r, n in res}, indent=1))
    print({r["name"]: n for r, n in res})


if __name__ == "__main__":
    extend() if "--extend" in sys.argv else main()
