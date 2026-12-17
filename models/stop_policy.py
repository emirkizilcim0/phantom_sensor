"""Learned "where to stop and listen" policy (12 Dec 2026).

The robot's Wi-Fi only senses while it stands still, and only near the line from the laptop (Tx) to the robot. So
WHERE it stops decides whether a hidden person can be sensed at all. A small convolutional network looks at the
robot's own map (seen free / seen occupied), the localization network's heatmap over unseen cells, and where the
robot and the Tx are (a 16 x 16 m crop around the robot), and scores every reachable cell as the next listening
stop. At run time the decision comes from this trained network (the project's AI-only rule).

Teacher (training only): slam/active_sensing.py's planner, which picks the stop whose Wi-Fi zone covers about half
of the heatmap (most information from one yes/no answer) minus a small cost per metre driven.

Test (validation builds, truth used only for scoring): the probability that the Wi-Fi catches the TRUE hidden
person (measured catch rate by detour, slam_out/active_sensing_study.json) when the robot stays where it is, goes
to the planner's stop, or goes to the network's stop.

    python -m models.stop_policy data       # heatmaps + teacher stops -> D:/kiroshi_cache/stop_policy_*.npz
    python -m models.stop_policy train      # -> slam_out/stop_policy.pt
    python -m models.stop_policy test
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from torch import nn

from models.tracking_common import CELL

CROP = 64                                             # cells (16 m) around the robot
NEAR, MAX_PATH, CLEARANCE, DRIVE_COST, MIN_MOVE = 1.5, 8.0, 0.35, 0.03, 1.0
OUT = Path("D:/kiroshi_cache")
CK = Path("slam_out/stop_policy.pt")


def entropy(q):
    q = np.clip(q, 1e-6, 1 - 1e-6)
    return -(q * np.log2(q) + (1 - q) * np.log2(1 - q))


def teacher(occ, free, heat_blind, start, centres, tx):
    """The planner on arrays: (best cell, candidate mask) or None. heat_blind: heatmap on unseen cells [H, W]."""
    from slam.active_sensing import reachable
    clear = ndimage.distance_transform_edt(~occ) * CELL
    stops = free & (clear >= CLEARANCE)
    ok = free & (clear >= max(CELL, min(CLEARANCE, clear[start])))
    ok[start] = True
    dist, _ = reachable(ok, start, MAX_PATH / CELL)
    robot = centres[start]
    cand = np.isfinite(dist) & stops & (np.linalg.norm(centres - robot, axis=-1) >= MIN_MOVE)
    if not cand.any() or heat_blind.sum() <= 0:
        return None
    belief = heat_blind / heat_blind.sum()
    rr, cc = np.nonzero(cand)
    rx = centres[rr, cc]                                      # [C, 2]
    flat = centres.reshape(-1, 2)
    det = (np.linalg.norm(flat - tx, axis=1)[None] + np.linalg.norm(flat[None] - rx[:, None], axis=2)
           - np.linalg.norm(rx - tx, axis=1)[:, None])         # [C, N]
    q = ((det <= NEAR) * belief.ravel()[None]).sum(1)
    score = entropy(q) - DRIVE_COST * dist[rr, cc] * CELL
    k = int(np.argmax(score))
    return (int(rr[k]), int(cc[k])), cand


def crop(a, start, fill=0.0):
    h, w = a.shape[-2:]
    out = np.full(a.shape[:-2] + (CROP, CROP), fill, np.float32)
    r0, c0 = start[0] - CROP // 2, start[1] - CROP // 2
    rs, cs = max(0, r0), max(0, c0)
    re, ce = min(h, r0 + CROP), min(w, c0 + CROP)
    out[..., rs - r0:re - r0, cs - c0:ce - c0] = a[..., rs:re, cs:ce]
    return out


def sample_inputs(occ, free, heat_blind, start, centres, tx):
    """[5, CROP, CROP]: seen occupied, seen free, heatmap on unseen cells (sum 1), robot, distance to the Tx."""
    hb = heat_blind / max(heat_blind.sum(), 1e-12)
    robot = np.zeros(occ.shape, np.float32)
    robot[start] = 1
    dtx = np.linalg.norm(centres - tx, axis=-1) / 10.0
    return crop(np.stack([occ, free, hb * 100, robot, dtx]).astype(np.float32), start)


def make_data(role):
    from models.multi_person_nets import load_net, load_set, run_mission
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loc = load_net("localization").to(dev)
    curve = json.loads(Path("slam_out/active_sensing_study.json").read_text())["curve"]
    X, M, Y, meta = [], [], [], []
    for m in load_set(role, conditions={"t0"} if role == "train" else {"clear"}, devices=0.35):
        heat = torch.sigmoid(run_mission(loc, m, dev)[0]).numpy()
        h, w = m.grid.shape
        centres = m.grid.centres
        tx = np.asarray(m.tx[:2], float)
        for i in range(30, m.n, 40):
            g = m.frames(i, i + 1)[0][0]
            occ, free = g[0] > 0.5, g[1] > 0.5
            blind = ~occ & ~((g[2] > 0) | (g[3] > 0))
            r, c, ok = m.grid.index(m.robot[i, :2][None])
            if not ok[0]:
                continue
            start = (int(r[0]), int(c[0]))
            t = teacher(occ, free, heat[i] * blind, start, centres, tx)
            if t is None:
                continue
            (tr, tc), cand = t
            X.append(sample_inputs(occ, free, heat[i] * blind, start, centres, tx))
            M.append(crop(cand.astype(np.float32), start))
            yr, yc = tr - (start[0] - CROP // 2), tc - (start[1] - CROP // 2)
            if not (0 <= yr < CROP and 0 <= yc < CROP):
                X.pop(); M.pop()
                continue
            Y.append(yr * CROP + yc)
            hidden = m.people[i][m.status[i] == 2]
            meta.append(dict(origin=(start[0] - CROP // 2, start[1] - CROP // 2), start=start, tx=tx.tolist(),
                             hidden=hidden.tolist(), grid_origin=np.asarray(m.grid.origin).tolist()))
        print(f"{m.name}: {len(Y)} samples so far", flush=True)
    np.savez_compressed(OUT / f"stop_policy_{role}.npz", X=np.array(X, np.float32), M=np.array(M, np.float32),
                        Y=np.array(Y, np.int64), meta=np.array(json.dumps(meta)))


class StopNet(nn.Module):
    def __init__(self, w=32):
        super().__init__()
        c = lambda i, o, d: nn.Sequential(nn.Conv2d(i, o, 3, padding=d, dilation=d), nn.GroupNorm(8, o), nn.ReLU())
        self.body = nn.Sequential(c(5, w, 1), c(w, w, 2), c(w, w, 4), c(w, w, 8), c(w, w, 1), nn.Conv2d(w, 1, 1))

    def forward(self, x):
        return self.body(x)[:, 0]


def train():
    d = np.load(OUT / "stop_policy_train.npz")
    v = np.load(OUT / "stop_policy_validation.npz")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = StopNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    X, M, Y = map(torch.from_numpy, (d["X"], d["M"], d["Y"]))
    XV, MV, YV = map(torch.from_numpy, (v["X"], v["M"], v["Y"]))
    rng = np.random.default_rng(0)
    best = None
    for step in range(3000):
        idx = rng.integers(0, len(Y), 64)
        x, m, y = X[idx].to(dev), M[idx].to(dev), Y[idx].to(dev)
        if rng.random() < 0.5:                           # mirror augmentation (labels follow)
            x, m = x.flip(-1), m.flip(-1)
            y = (y // CROP) * CROP + (CROP - 1 - y % CROP)
        logit = net(x).flatten(1).masked_fill(m.flatten(1) <= 0, -1e4)
        loss = nn.functional.cross_entropy(logit, y)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 250 == 0 or step == 2999:
            with torch.no_grad():
                lv = torch.cat([net(XV[i:i + 256].to(dev)).flatten(1).masked_fill(MV[i:i + 256].to(dev).flatten(1) <= 0, -1e4).cpu()
                                for i in range(0, len(YV), 256)])
            pred = lv.argmax(1)
            near = (((pred // CROP - YV // CROP) ** 2 + (pred % CROP - YV % CROP) ** 2).float().sqrt() <= 4).float().mean().item()
            print(f"step {step} loss {loss.item():.3f}  validation: same cell as the planner within 1 m {near:.0%}", flush=True)
            if best is None or near > best[0]:
                best = (near, {k: t.detach().cpu().clone() for k, t in net.state_dict().items()})
    torch.save(dict(kind="stop_policy_v1", weights=best[1], crop=CROP), CK)
    print(f"saved {CK} (validation within 1 m of the planner's stop: {best[0]:.0%})")


def test():
    from models.active_sensing_study import p_catch
    curve = json.loads(Path("slam_out/active_sensing_study.json").read_text())["curve"]
    v = np.load(OUT / "stop_policy_validation.npz")
    meta = json.loads(str(v["meta"]))
    net = StopNet()
    net.load_state_dict(torch.load(CK, map_location="cpu", weights_only=True)["weights"])
    net.eval()
    with torch.no_grad():
        logit = torch.cat([net(torch.from_numpy(v["X"][i:i + 256])).flatten(1).masked_fill(
            torch.from_numpy(v["M"][i:i + 256]).flatten(1) <= 0, -1e4) for i in range(0, len(v["Y"]), 256)])
    pred = logit.argmax(1).numpy()
    res = {"stay": [], "planner": [], "network": []}
    for k, mt in enumerate(meta):
        if not mt["hidden"]:
            continue
        o = np.asarray(mt["grid_origin"])
        cell = lambda rc: o + (np.array([rc[1], rc[0]]) + 0.5) * CELL
        to_abs = lambda flat: (mt["origin"][0] + flat // CROP, mt["origin"][1] + flat % CROP)
        people, tx = np.asarray(mt["hidden"]), np.asarray(mt["tx"])
        for name, rc in (("stay", tuple(mt["start"])), ("planner", to_abs(int(v["Y"][k]))), ("network", to_abs(int(pred[k])))):
            res[name].append(float(p_catch(curve, people, cell(rc)[None], tx)[0]))
    out = {k: round(float(np.mean(x)), 4) for k, x in res.items()}
    out["moments with a hidden person"] = len(res["stay"])
    Path("slam_out/stop_policy_test.json").write_text(json.dumps(out, indent=1) + "\n")
    print("chance the Wi-Fi catches the hidden person:", json.dumps(out))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "data":
        for role in ("validation", "train"):
            make_data(role)
    elif cmd == "train":
        train()
    else:
        test()
