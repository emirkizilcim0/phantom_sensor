"""F1 feasibility (13 Dec 2026, rule F1 in slam_out/active/rules.txt): can a LEARNED evidence accumulator use the saved
three-stop observations at least as well as a plain average? DEVELOPMENT rooms only (sealed test rooms are not read).

Data: D:/kiroshi_cache/spatial/features.pkl, role "dev": per scenario five 10 s observations (s1, c, s3, c, c) judged by
the frozen v4 Wi-Fi network: P(person) and the 8-value embedding (the detour value is DROPPED: strict). Hidden person
(matched + realistic, never seen by the LiDAR) vs empty. Steps: three stops (s1, c, s3) or the same place (c, c, c).
Learned: models/active_sensing_nets.EvidenceAccumulator (gated GRU, no map input), trained leave-one-room-group-out
(overlapping windows grouped), 3 seeds averaged. Diagnostics: single observation, plain average of P.

    python -m models.accumulator_feasibility       -> slam_out/active/f1_feasibility.json
"""
from __future__ import annotations

import json
import os
import pickle
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from models.active_sensing_nets import OBS_DIM, EvidenceAccumulator

torch.set_num_threads(2)
OBS_T0 = (0, 12, 24, 36, 46)


def sequences(rows, plan, order):
    """[N, 3, OBS_DIM] inputs in the route frame of each room (robot pose, move since last step, Tx relative)."""
    rooms = {r["name"]: r for r in plan["dev"]}
    X = []
    for r in rows:
        room = rooms[r["room"]]
        c, u = np.array(room["c"]), np.array(room["u"])
        R = np.array([u, [-u[1], u[0]]])
        to = lambda q: (np.asarray(q, float) - c) @ R.T
        stops = [to(s) for s in room["stops"]]
        stop_of = (0, 1, 2, 1, 1)
        tx = to(room["tx"][r["tx_key"]])
        seq, prev = [], stops[0]
        for i, o in enumerate(order):
            pos = stops[stop_of[o]]
            e = r["emb"][o]                                  # [P, detour, emb8]  -> P and emb8 only
            seq.append(np.r_[e[0], e[2:10], 1.0, (OBS_T0[o] + 10) / 60.0, pos / 5.0, 1.0, 0.0, (pos - prev) / 5.0,
                             (tx - pos) / 5.0])
            prev = pos
        X.append(np.array(seq, np.float32))
    return np.stack(X)


def groups_of(rows):
    """Room groups: development windows overlapping by > 10 % count as one unit (slam_out/strict/overlap_audit)."""
    plan = json.loads(Path("slam_out/spatial/plan.json").read_text())
    win = {r["name"]: (r["area"], r["window"]) for r in plan["dev"]}
    names = sorted({r["room"] for r in rows})

    def ov(a, b):
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        return ix * iy / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    parent = {n: n for n in names}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if win[a][0] == win[b][0] and ov(win[a][1], win[b][1]) > 0.10:
                parent[find(a)] = find(b)
    return {n: find(n) for n in names}


def train_eval(X, y, grp, seeds=(0, 1, 2), epochs=60):
    pred = np.zeros((len(seeds), len(y)))
    for si, seed in enumerate(seeds):
        for g in np.unique(grp):
            te, tr = grp == g, grp != g
            torch.manual_seed(seed)
            net = EvidenceAccumulator("gated-gru", d=32, use_map=False)
            opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
            xt, yt = torch.from_numpy(X[tr]), torch.from_numpy(y[tr].astype(np.float32))
            w = torch.where(yt > 0, 1.0, float((y[tr] == 1).sum() / max(1, (y[tr] == 0).sum())))
            for _ in range(epochs):
                o = net(xt)
                l = (nn_bce(o["presence"][:, -1], yt) * w).mean() + 0.3 * nn_bce(o["presence"], yt[:, None].expand(-1, X.shape[1])).mean()
                opt.zero_grad()
                l.backward()
                opt.step()
            with torch.no_grad():
                pred[si, te] = torch.sigmoid(net(torch.from_numpy(X[te]))["presence"][:, -1]).numpy()
    return pred.mean(0)


def nn_bce(a, b):
    return torch.nn.functional.binary_cross_entropy_with_logits(a, b, reduction="none")


def boot_diff(y, a, b, grp, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    U = np.unique(grp)
    d = []
    for _ in range(n):
        m = np.concatenate([np.flatnonzero(grp == u) for u in rng.choice(U, len(U))])
        if y[m].all() or not y[m].any():
            continue
        d.append(roc_auc_score(y[m], a[m]) - roc_auc_score(y[m], b[m]))
    return [round(float(np.quantile(d, 0.025)), 3), round(float(np.quantile(d, 0.975)), 3)]


def main():
    plan = json.loads(Path("slam_out/spatial/plan.json").read_text())
    rows = [r for r in pickle.load(open("D:/kiroshi_cache/spatial/features.pkl", "rb")) if r["role"] == "dev" and not r["seen"]]
    y = np.array([r["kind"] != "empty" for r in rows]).astype(int)
    gmap = groups_of(rows)
    grp = np.array([gmap[r["room"]] for r in rows])
    P = np.array([r["p_obs"] for r in rows])
    res = dict(scenarios=len(rows), person=int(y.sum()), empty=int((1 - y).sum()), room_groups=int(len(np.unique(grp))))
    scores = {"single observation (c)": P[:, 1], "average, three stops (diagnostic)": P[:, [0, 1, 2]].mean(1),
              "average, same place (diagnostic)": P[:, [1, 3, 4]].mean(1)}
    X3, Xs = sequences(rows, plan, (0, 1, 2)), sequences(rows, plan, (1, 3, 4))
    scores["learned, three stops"] = train_eval(X3, y, grp)
    scores["learned, same place"] = train_eval(Xs, y, grp)
    res["auc"] = {k: round(float(roc_auc_score(y, v)), 4) for k, v in scores.items()}
    res["learned3 - average3 (CI)"] = boot_diff(y, scores["learned, three stops"], scores["average, three stops (diagnostic)"], grp)
    res["learned3 - single (CI)"] = boot_diff(y, scores["learned, three stops"], scores["single observation (c)"], grp)
    res["learned3 - learned same place (CI)"] = boot_diff(y, scores["learned, three stops"], scores["learned, same place"], grp)
    a = res["auc"]
    cont = a["learned, three stops"] >= a["single observation (c)"] + 0.03 and a["learned, three stops"] >= a["average, three stops (diagnostic)"] - 0.02
    strong = a["learned, three stops"] - a["average, three stops (diagnostic)"] >= 0.03 and res["learned3 - average3 (CI)"][0] > 0
    stop = a["learned, three stops"] < a["single observation (c)"]
    res["F1"] = "STRONG" if strong else ("CONTINUE" if cont else ("STOP" if stop else "WEAK (neither continue nor stop)"))
    Path("slam_out/active/f1_feasibility.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
