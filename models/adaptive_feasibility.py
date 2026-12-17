"""Context-conditioning feasibility (13 Dec 2026). DEVELOPMENT rooms only; EXPLORATORY (v4 embedding, detour inherited).
Rules: slam_out/adaptive_sensing/rules.txt. Modules: models/adaptive_nets.py.

    python -m models.adaptive_feasibility observability   -> slam_out/adaptive_sensing/observability.json
    python -m models.adaptive_feasibility presence        -> slam_out/adaptive_sensing/feasibility.json
    python -m models.adaptive_feasibility spatial         -> slam_out/adaptive_sensing/ablations.json
    python -m models.adaptive_feasibility figures         -> slam_out/adaptive_sensing/figures/*.png

Inputs per stop (causal): P(person) and the 8-value embedding of the frozen v4 Wi-Fi network (detour value dropped),
robot stop in the route frame (relative), move since the previous stop, Tx relative to the stop, elapsed time and
duration; optional online-map context (route LiDAR only; the map at the decision stop). Never: person position, true
map, wall counts, detour, room / building identity, absolute dataset coordinates.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from models.accumulator_feasibility import groups_of
from models.adaptive_nets import EMB, FilmAccumulator, NeuralSpatialScorer, params

torch.set_num_threads(2)
OUT = Path("slam_out/adaptive_sensing")
OBS_T0, STOP_OF = (0, 12, 24, 36, 46), (0, 1, 2, 1, 1)
SEEDS, EPOCHS = (0, 1, 2), 60


# =========================================================================== data
def load():
    plan = json.loads(Path("slam_out/spatial/plan.json").read_text())
    rooms = {r["name"]: r for r in plan["dev"]}
    rows = [r for r in pickle.load(open("D:/kiroshi_cache/spatial/features.pkl", "rb")) if r["role"] == "dev"]
    metas = {}
    for name in sorted({r["room"] for r in rows}):
        d = np.load(f"D:/kiroshi_cache/spatial/{name}.npz", allow_pickle=True)
        metas[name] = (json.loads(str(d["meta"]))["scenarios"], d)
    k = {}
    for r in rows:                                          # attach the scenario record (same order as rendered)
        i = k.get(r["room"], 0)
        k[r["room"]] = i + 1
        r["scenario"] = metas[r["room"]][0][i]
        assert r["scenario"]["kind"] == r["kind"] and r["scenario"]["tx_key"] == r["tx_key"]
    rows = [r for r in rows if not r["seen"]]
    return rows, rooms, metas


def frame(room):
    c, u = np.array(room["c"]), np.array(room["u"])
    R = np.array([u, [-u[1], u[0]]])
    return lambda q: (np.asarray(q, float) - c) @ R.T


def step_inputs(r, room, order):
    """P [T,1], emb [T,8], context groups (pose 4, move 2, tx 2, time 2)."""
    to = frame(room)
    stops = [to(s) for s in room["stops"]]
    tx = to(room["tx"][r["tx_key"]])
    P, E, pose, move, txr, tim = [], [], [], [], [], []
    prev = stops[0]
    for o in order:
        pos = stops[STOP_OF[o]]
        e = r["emb"][o]
        P.append([e[0]]), E.append(e[2:2 + EMB])
        pose.append([pos[0] / 5, pos[1] / 5, 1.0, 0.0]), move.append((pos - prev) / 5), txr.append((tx - pos) / 5)
        tim.append([(OBS_T0[o] + 10) / 60.0, 1.0])
        prev = pos
    f = lambda a: np.asarray(a, np.float32)
    return f(P), f(E), dict(pose=f(pose), move=f(move), tx=f(txr), time=f(tim))


# =========================================================================== observability (diagnostic only)
TOL = 1e-5                                  # relative; simulated receiver noise is 2e-2, so this is "no person effect"


def observability():
    """Clean complex renders (no noise added): per occupied observation - zero, static, identical to the empty
    scenario at the same stop / Tx, weak (relative temporal variation < 2 %, the simulated receiver-noise level), strong."""
    res, cats, sens = {}, {}, []
    for f in sorted(Path("D:/kiroshi_cache/complex_csi/sim_v1").glob("dev_*_2.462.npz")):
        d = np.load(f, allow_pickle=True)
        meta = json.loads(str(d["meta"]))
        cfr, sc = d["cfr"][:, :, 0], meta["scenarios"]
        room = meta["room"]["name"]
        empty = {(s["tx_key"]): i for i, s in enumerate(sc) if s["kind"] == "empty" and s["rep"] == 0}
        for i, s in enumerate(sc):
            if s["kind"] != "matched":
                continue
            per = []
            for o in range(cfr.shape[1]):
                h, h0 = cfr[i, o], cfr[empty[s["tx_key"]], o]
                a = np.abs(h)
                if not np.any(a):
                    per.append("zero")
                    continue
                rel = float(np.median(a.std(0) / (a.mean(0) + 1e-12)))
                diff = float(np.abs(h - h0).max() / (np.abs(h0).mean() + 1e-12))
                if diff < TOL:
                    per.append("identical to empty")
                elif rel < TOL:
                    per.append("static")
                else:
                    per.append("strong" if rel >= 0.02 else "weak")
                sens.append((rel, diff))
            cats[(room, s["tx_key"], s["label"], s["rep"])] = per
    flat = [c for v in cats.values() for c in v]
    res["occupied_observations"] = len(flat)
    res["counts"] = {k: flat.count(k) for k in ("zero", "identical to empty", "static", "weak", "strong")}
    seq = {}
    for key, per in cats.items():
        three = per[:3]
        seq[key] = ("unobservable (all 3 stops zero / static / identical)" if all(c in ("zero", "static", "identical to empty") for c in three)
                    else "strong at >= 1 stop" if "strong" in three else "weak only")
    res["three_stop_sequences"] = {k: list(seq.values()).count(k) for k in sorted(set(seq.values()))}
    sv = np.array(sens)
    res["thresholds"] = dict(identical_or_static_relative=TOL, weak_below_relative_variation=0.02,
                             sensitivity={f"{t:g}": dict(identical=int((sv[:, 1] < t).sum()), static_amplitude=int((sv[:, 0] < t).sum()))
                                          for t in (1e-7, 1e-5, 1e-4)})
    res["note"] = ("Matched scenarios only (the complex renders hold matched + empty). The amplitude renders used by the "
                   "feasibility tests jitter the person by <= 0.15 m, so categories transfer approximately.")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "observability.json").write_text(json.dumps(res, indent=1) + "\n")
    with open(OUT / "observability_categories.pkl", "wb") as fh:
        pickle.dump(seq, fh)
    print(json.dumps(res, indent=1))


def category_of(r, seq):
    s = r["scenario"]
    return seq.get((r["room"], s["tx_key"], s["label"], s["rep"])) if s["kind"] == "matched" else None


# =========================================================================== presence
VARIANTS = {   # name: (FilmAccumulator kwargs, context groups used, wifi mode)
    "A3 GRU + concatenated context": (dict(film=False, gated=False, concat_ctx=True), ("pose", "move", "tx", "time"), "real"),
    "A4 wider GRU (param-matched)": (dict(film=False, gated=False, concat_ctx=True, d=44), ("pose", "move", "tx", "time"), "real"),
    "A5 FiLM GRU": (dict(film=True, gated=False, concat_ctx=False), ("pose", "move", "tx", "time"), "real"),
    "A6 FiLM gated GRU": (dict(film=True, gated=True, concat_ctx=False), ("pose", "move", "tx", "time"), "real"),
    "A7 FiLM gated GRU + map": (dict(film=True, gated=True, concat_ctx=False), ("pose", "move", "tx", "time", "map"), "real"),
    "C1 context only (no Wi-Fi)": (dict(film=False, gated=False, concat_ctx=True), ("pose", "move", "tx", "time"), "zero"),
    "C5 A6 with shuffled context": (dict(film=True, gated=True, concat_ctx=False), ("pose", "move", "tx", "time"), "real+shufctx"),
    "C9 time + trajectory only": (dict(film=False, gated=False, concat_ctx=True), ("pose", "move", "time"), "zero"),
    "C4 A7 with shuffled Wi-Fi": (dict(film=True, gated=True, concat_ctx=False), ("pose", "move", "tx", "time", "map"), "shuffled"),
}


def tensors(rows, rooms, order, groups, mode, rng):
    P, E, C = [], [], {g: [] for g in groups}
    for r in rows:
        p, e, c = step_inputs(r, rooms[r["room"]], order)
        P.append(p), E.append(e)
        for g in groups:
            C[g].append(np.repeat((np.asarray(r["map"], np.float32) / 20.0)[None], len(order), 0) if g == "map" else c[g])
    P, E = np.stack(P), np.stack(E)
    if mode == "zero":
        P, E = np.zeros_like(P), np.zeros_like(E)
    if mode == "shuffled":                                   # whole sequences, within room x Tx groups
        key = np.array([f"{r['room']}|{r['tx_key']}" for r in rows])
        idx = np.arange(len(rows))
        for k in np.unique(key):
            m = np.flatnonzero(key == k)
            idx[m] = m[rng.permutation(len(m))]
        P, E = P[idx], E[idx]
    C = {g: np.stack(v) for g, v in C.items()}
    if mode == "real+shufctx":
        perm = rng.permutation(len(rows))
        C = {g: v[perm] for g, v in C.items()}
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a))
    return t(P), t(E), {g: t(v) for g, v in C.items()}


def fit_predict(kw, groups, P, E, C, y, tr, te, seed):
    torch.manual_seed(seed)
    net = FilmAccumulator({g: C[g].shape[-1] for g in groups}, **kw)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
    yt = torch.from_numpy(y[tr].astype(np.float32))
    w = torch.where(yt > 0, 1.0, float((y[tr] == 1).sum() / max(1, (y[tr] == 0).sum())))
    sub = lambda X, m: {g: v[m] for g, v in X.items()}
    for _ in range(EPOCHS):
        o = net(P[tr], E[tr], sub(C, tr))["presence"]
        l = (torch.nn.functional.binary_cross_entropy_with_logits(o[:, -1], yt, reduction="none") * w).mean()
        opt.zero_grad()
        l.backward()
        opt.step()
    with torch.no_grad():
        out = net(P[te], E[te], sub(C, te))
    return torch.sigmoid(out["presence"][:, -1]).numpy(), net, out


def boot(y, a, b, grp, n=2000):
    rng = np.random.default_rng(0)
    U = np.unique(grp)
    d = []
    for _ in range(n):
        m = np.concatenate([np.flatnonzero(grp == u) for u in rng.choice(U, len(U))])
        if y[m].all() or not y[m].any():
            continue
        d.append(roc_auc_score(y[m], a[m]) - roc_auc_score(y[m], b[m]))
    return [round(float(np.quantile(d, 0.025)), 4), round(float(np.quantile(d, 0.975)), 4)]


def presence():
    from models.accumulator_feasibility import train_eval, sequences
    rows, rooms, _ = load()
    y = np.array([r["kind"] != "empty" for r in rows]).astype(int)
    gmap = groups_of(rows)
    grp = np.array([gmap[r["room"]] for r in rows])
    Pobs = np.array([r["p_obs"] for r in rows])
    scores = {"A0 single observation (c)": Pobs[:, 1], "A1 average of three stops (diagnostic)": Pobs[:, [0, 1, 2]].mean(1)}
    plan = json.loads(Path("slam_out/spatial/plan.json").read_text())
    scores["A2 existing gated GRU (reproduction)"] = train_eval(sequences(rows, plan, (0, 1, 2)), y, grp)
    film_logs = {}
    nparams = {}
    for name, (kw, groups, mode) in VARIANTS.items():
        pred = np.zeros((len(SEEDS), len(y)))
        for si, seed in enumerate(SEEDS):
            rng = np.random.default_rng(seed)
            P, E, C = tensors(rows, rooms, (0, 1, 2), groups, mode, rng)
            for g in np.unique(grp):
                te, tr = grp == g, grp != g
                pred[si, te], net, out = fit_predict(kw, groups, P, E, C, y, tr, te, seed)
                if out["film"] is not None and si == 0:
                    film_logs.setdefault(name, []).append(np.concatenate([out["film"][0].numpy().reshape(-1, EMB),
                                                                          out["film"][1].numpy().reshape(-1, EMB)], 1))
        nparams[name] = params(net)
        scores[name] = pred.mean(0)
        print(name, round(float(roc_auc_score(y, scores[name])), 4), "params", nparams[name], flush=True)
    seq = pickle.load(open(OUT / "observability_categories.pkl", "rb")) if (OUT / "observability_categories.pkl").is_file() else {}
    cat = np.array([category_of(r, seq) or ("empty" if r["kind"] == "empty" else "realistic (no category)") for r in rows])
    res = dict(exploratory="v4 embedding (inherited detour supervision); development rooms only", scenarios=len(rows),
               person=int(y.sum()), empty=int((1 - y).sum()), groups=int(len(np.unique(grp))), params=nparams,
               auc={k: round(float(roc_auc_score(y, v)), 4) for k, v in scores.items()})
    for k, v in scores.items():
        th = np.quantile(v[y == 0], 0.90)                            # 10% FA (48 empties: 5% would be ~2 scenarios)
        res.setdefault("recall_at_10pct_fa", {})[k] = round(float(np.mean(v[y == 1] > th)), 4)
    base = max(("A3 GRU + concatenated context", "A4 wider GRU (param-matched)"), key=lambda k: res["auc"][k])
    res["strongest_conventional"] = base
    for k in ("A5 FiLM GRU", "A6 FiLM gated GRU", "A7 FiLM gated GRU + map"):
        res.setdefault("paired_vs_strongest_conventional", {})[k] = dict(diff=round(res["auc"][k] - res["auc"][base], 4), ci95=boot(y, scores[k], scores[base], grp))
    res["A6 vs C5 shuffled context"] = dict(diff=round(res["auc"]["A6 FiLM gated GRU"] - res["auc"]["C5 A6 with shuffled context"], 4),
                                            ci95=boot(y, scores["A6 FiLM gated GRU"], scores["C5 A6 with shuffled context"], grp))
    a2 = res["auc"]["A2 existing gated GRU (reproduction)"]
    res["P1 reproduction"] = dict(auc=a2, reference=0.7319, ok=bool(abs(a2 - 0.7319) <= 0.02))
    p2 = [k for k, v in res["paired_vs_strongest_conventional"].items() if v["diff"] >= 0.03 and v["ci95"][0] > 0]
    res["P2 FiLM benefit"] = dict(passing=p2, verdict="FiLM better" if p2 and res["A6 vs C5 shuffled context"]["diff"] >= 0.03 else "no measurable FiLM benefit")
    res["P3 shortcuts"] = {k: dict(auc=res["auc"][k], ok=res["auc"][k] <= 0.60) for k in ("C1 context only (no Wi-Fi)", "C9 time + trajectory only")}
    # sensitivity by observability category (person scenarios of a category vs all empties)
    res["by_observability"] = {}
    for c in sorted(set(cat) - {"empty"}):
        m = (cat == c) | (cat == "empty")
        res["by_observability"][c] = dict(n=int((cat == c).sum()), **{k: round(float(roc_auc_score(y[m], v[m])), 3)
                                                                      for k, v in scores.items() if k.startswith(("A1", "A3", "A4", "A6"))})
    if film_logs:
        res["film_parameters"] = {k: dict(scale_minus_1_mean_abs=round(float(np.abs(np.concatenate(v)[:, :EMB]).mean()), 4),
                                          scale_minus_1_p95=round(float(np.percentile(np.abs(np.concatenate(v)[:, :EMB]), 95)), 4),
                                          offset_mean_abs=round(float(np.abs(np.concatenate(v)[:, EMB:]).mean()), 4))
                                  for k, v in film_logs.items()}
        with open(OUT / "film_logs.pkl", "wb") as fh:
            pickle.dump(film_logs, fh)
    (OUT / "feasibility.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("auc", "P1 reproduction", "P2 FiLM benefit", "P3 shortcuts", "strongest_conventional")}, indent=1))


# =========================================================================== spatial
CELL, HALF = 0.5, 5.0


def online_grid(room, d):
    """Route-frame online map (route scans only) aggregated to 0.5 m cells: free / occupied / unknown fractions."""
    res = 0.1
    to = frame(room)
    n = int(2 * HALF / res)
    free = np.zeros((n, n), np.int32)
    hit = np.zeros((n, n), np.int32)
    steps = np.arange(0.12, 12.0, res * 0.8)
    ang, dist, poses = d["angles"], d["dists"], d["poses"]

    def idx(pts):
        q = to(pts)
        i, j = ((q[:, 1] + HALF) / res).astype(int), ((q[:, 0] + HALF) / res).astype(int)
        ok = (i >= 0) & (i < n) & (j >= 0) & (j < n)
        return i[ok], j[ok]
    for k in range(len(poses)):
        x, y, hd = poses[k]
        rays = hd + np.radians(360.0 - ang[k])
        r = dist[k] / 1000.0
        m = steps[:, None] < r[None]
        np.add.at(free, idx(np.c_[(x + steps[:, None] * np.cos(rays)[None])[m], (y + steps[:, None] * np.sin(rays)[None])[m]]), 1)
        e = r < 11.9
        np.add.at(hit, idx(np.c_[x + r[e] * np.cos(rays[e]), y + r[e] * np.sin(rays[e])]), 1)
    occ = (hit >= 2) & (hit * 3 >= free)
    fr = (free > 0) & ~occ
    k = int(CELL / res)
    agg = lambda a: a.reshape(n // k, k, n // k, k).mean(axis=(1, 3))
    return np.stack([agg(fr), agg(occ), agg(~fr & ~occ)], -1)          # [20, 20, 3]


def spatial_inputs(rows, rooms, metas):
    from scipy.ndimage import uniform_filter
    grids, cand_cache = {}, {}
    n = int(2 * HALF / CELL)
    cx = (np.arange(n) + 0.5) * CELL - HALF
    X, Y = np.meshgrid(cx, cx)
    cells = np.c_[X.ravel(), Y.ravel()]
    out = []
    for r in rows:
        room = rooms[r["room"]]
        if r["room"] not in grids:
            g = online_grid(room, metas[r["room"]][1])
            nb = np.stack([uniform_filter(g[..., c], 3) for c in range(3)], -1)
            grids[r["room"]] = np.concatenate([g.reshape(-1, 3), nb.reshape(-1, 3)], 1)
        to = frame(room)
        stops = np.array([to(s) for s in room["stops"]])
        tx = to(room["tx"][r["tx_key"]])
        key = (r["room"], r["tx_key"])
        if key not in cand_cache:
            rel = np.concatenate([(cells - s) / HALF for s in stops] + [(cells - tx) / HALF], 1)
            cand_cache[key] = np.concatenate([rel, grids[r["room"]]], 1).astype(np.float32)     # [400, 14]
        P, E, c = step_inputs(r, room, (0, 1, 2))
        wifi = np.concatenate([P, E], 1)
        stop_ctx = np.concatenate([c["pose"][:, :2], c["move"]], 1)
        s = r["scenario"]
        if s["person"] is None:
            target = 0
        else:
            pu = to(s.get("person_used", s["person"]))
            j = np.argmin(np.linalg.norm(cells - pu, axis=1))
            target = 1 + int(j) if np.all(np.abs(pu) < HALF) else -1                         # -1: outside the grid
        out.append(dict(cand=cand_cache[key], wifi=wifi, stops=stop_ctx, target=target,
                        person=None if s["person"] is None else to(s.get("person_used", s["person"])),
                        kind=s["kind"], tx_key=s["tx_key"], rep=s["rep"], label=s["label"], room=r["room"]))
    return out, cells


def spatial():
    rows, rooms, metas = load()
    data, cells = spatial_inputs(rows, rooms, metas)
    keep = [i for i, d in enumerate(data) if d["target"] >= 0]
    data = [data[i] for i in keep]
    rows = [rows[i] for i in keep]
    gmap = groups_of(rows)
    grp = np.array([gmap[r["room"]] for r in rows])
    T = lambda key: torch.from_numpy(np.stack([d[key] for d in data]).astype(np.float32))
    cand, wifi, stops = T("cand"), T("wifi"), T("stops")
    tgt = torch.tensor([d["target"] for d in data])
    mask = torch.ones(cand.shape[0], cand.shape[1])
    shuf_rng = np.random.default_rng(0)
    key = np.array([f"{d['room']}|{d['tx_key']}|{d['kind']}" for d in data])
    perm = np.arange(len(data))
    for k in np.unique(key):
        m = np.flatnonzero(key == k)
        perm[m] = m[shuf_rng.permutation(len(m))]
    # matched pairs for the swap control: same room, Tx, rep; label 0 <-> 1
    pair = np.full(len(data), -1)
    idx = {(d["room"], d["tx_key"], d["rep"], d["label"]): i for i, d in enumerate(data) if d["kind"] == "matched"}
    for (rm, tk, rp, lb), i in idx.items():
        pair[i] = idx.get((rm, tk, rp, 1 - lb), -1)
    modes = {"C2 online map only": ("map", False), "L2 shared scorer, concatenation": ("concat", False),
             "L3 candidate-specific FiLM": ("film", False), "L4 candidate FiLM per stop + GRU": ("film_temporal", False),
             "C4 L4 with shuffled Wi-Fi": ("film_temporal", True)}
    res = dict(exploratory="v4 embedding; development rooms; heatmap over 20 x 20 cells of 0.5 m in the route frame + EMPTY",
               scenarios=len(data), person=int(sum(d["person"] is not None for d in data)), groups=int(len(np.unique(grp))))
    probs_all = {}
    for name, (mode, shuffled) in modes.items():
        probs = np.zeros((len(SEEDS), len(data), cand.shape[1] + 1))
        swapped = np.zeros((len(SEEDS), len(data), cand.shape[1] + 1))
        for si, seed in enumerate(SEEDS):
            w = wifi[perm] if shuffled else wifi
            for g in np.unique(grp):
                te, tr = torch.from_numpy(grp == g), torch.from_numpy(grp != g)
                torch.manual_seed(seed)
                net = NeuralSpatialScorer(cand.shape[-1], stops.shape[-1], mode)
                opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
                for _ in range(EPOCHS):
                    l = torch.nn.functional.cross_entropy(net(cand[tr], w[tr], stops[tr], mask[tr]), tgt[tr])
                    opt.zero_grad()
                    l.backward()
                    opt.step()
                with torch.no_grad():
                    probs[si, te.numpy()] = torch.softmax(net(cand[te], w[te], stops[te], mask[te]), -1).numpy()
                    ti = np.flatnonzero(te.numpy())
                    sw = np.array([pair[i] if pair[i] >= 0 else i for i in ti])          # C10: swap matched Wi-Fi
                    swapped[si, ti] = torch.softmax(net(cand[te], w[torch.from_numpy(sw)], stops[te], mask[te]), -1).numpy()
        pr, ps = probs.mean(0), swapped.mean(0)
        probs_all[name] = pr
        res[name] = spatial_metrics(pr, ps, data, cells, grp, pair)
        res[name]["params"] = params(net)
        print(name, json.dumps({k: v for k, v in res[name].items() if not isinstance(v, dict)}), flush=True)
    best = max(("L2 shared scorer, concatenation", "L3 candidate-specific FiLM", "L4 candidate FiLM per stop + GRU"),
               key=lambda k: res[k]["matched_side_accuracy"])
    res["S2"] = dict(best_wifi_variant=best, side_vs_shuffled=round(res[best]["matched_side_accuracy"] - res["C4 L4 with shuffled Wi-Fi"]["matched_side_accuracy"], 4),
                     side_vs_shuffled_ci95=side_boot(probs_all[best], probs_all["C4 L4 with shuffled Wi-Fi"], data, cells, grp),
                     swap_flip_rate=res[best]["swap_flip_rate"])
    s2 = res["S2"]
    res["S2"]["verdict"] = ("position-dependent Wi-Fi information shown" if s2["side_vs_shuffled"] >= 0.10 and s2["side_vs_shuffled_ci95"][0] > 0
                            and s2["swap_flip_rate"] >= 0.60 else "NOT shown")
    (OUT / "ablations.json").write_text(json.dumps(res, indent=1) + "\n")
    np.savez_compressed(OUT / "spatial_probs.npz", cells=cells, **{k.split()[0]: v for k, v in probs_all.items()})
    print(json.dumps(res["S2"], indent=1))


def side_of(pr, cells):
    m = pr[:, 1:]
    return (m[:, cells[:, 0] > 0].sum(1) > m[:, cells[:, 0] < 0].sum(1)).astype(int)


def spatial_metrics(pr, ps, data, cells, grp, pair):
    person = np.array([d["person"] is not None for d in data])
    matched = np.array([d["kind"] == "matched" for d in data])
    lab = np.array([d["label"] if d["label"] is not None else -1 for d in data])
    side = side_of(pr, cells)
    arg = pr.argmax(1)
    err = np.array([np.inf if (a == 0 or not p) else float(np.linalg.norm(cells[a - 1] - d["person"]))
                    for a, p, d in zip(arg, person, data)])
    e = err[person]
    flips = [side_of(ps[i:i + 1], cells)[0] != side[i] for i in np.flatnonzero(matched & (pair >= 0))]
    return dict(matched_side_accuracy=round(float(np.mean(side[matched] == lab[matched])), 4),
                within_1m=round(float(np.mean(e <= 1)), 4), within_2m=round(float(np.mean(e <= 2)), 4),
                within_3m=round(float(np.mean(e <= 3)), 4),
                median_error_m_detected=round(float(np.median(e[np.isfinite(e)])), 3) if np.isfinite(e).any() else None,
                missed_as_empty=round(float(np.mean(~np.isfinite(e))), 4),
                p_empty_auc=round(float(roc_auc_score(~person, pr[:, 0])), 4) if (~person).any() else None,
                swap_flip_rate=round(float(np.mean(flips)), 4) if flips else None)


def side_boot(pa, pb, data, cells, grp, n=2000):
    matched = np.array([d["kind"] == "matched" for d in data])
    lab = np.array([d["label"] if d["label"] is not None else -1 for d in data])
    a, b = side_of(pa, cells) == lab, side_of(pb, cells) == lab
    rng = np.random.default_rng(0)
    U = np.unique(grp[matched])
    d = []
    for _ in range(n):
        m = np.concatenate([np.flatnonzero(matched & (grp == u)) for u in rng.choice(U, len(U))])
        d.append(a[m].mean() - b[m].mean())
    return [round(float(np.quantile(d, 0.025)), 4), round(float(np.quantile(d, 0.975)), 4)]


# =========================================================================== figures
def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = OUT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if (OUT / "film_logs.pkl").is_file():
        logs = pickle.load(open(OUT / "film_logs.pkl", "rb"))
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        for k, v in logs.items():
            v = np.concatenate(v)
            ax[0].hist(v[:, :EMB].ravel(), bins=60, alpha=0.5, label=k)
            ax[1].hist(v[:, EMB:].ravel(), bins=60, alpha=0.5, label=k)
        ax[0].set_title("FiLM: generated scale - 1 (per feature, per stop)")
        ax[1].set_title("FiLM: generated offset")
        ax[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(fig_dir / "film_parameters.png", dpi=120)
    if (OUT / "spatial_probs.npz").is_file():
        z = np.load(OUT / "spatial_probs.npz")
        cells = z["cells"]
        rows, rooms, metas = load()
        data, _ = spatial_inputs(rows, rooms, metas)
        data = [d for d in data if d["target"] >= 0]
        show = [i for i, d in enumerate(data) if d["kind"] == "matched"][:3]
        keys = [k for k in ("C2", "L4", "C4") if k in z.files]
        fig, ax = plt.subplots(len(show), len(keys), figsize=(3.3 * len(keys), 3.2 * len(show)))
        n = int(np.sqrt(len(cells)))
        for a, i in enumerate(show):
            for b, k in enumerate(keys):
                h = z[k][i, 1:].reshape(n, n)
                axx = ax[a, b]
                axx.imshow(h, origin="lower", extent=[-5, 5, -5, 5], cmap="magma")
                p = data[i]["person"]
                axx.plot(p[0], p[1], "c*", ms=12)
                axx.plot([-2, 0, 2], [0, 0, 0], "w.-", ms=6)
                axx.set_title(f"{k} | P(empty) {z[k][i, 0]:.2f}", fontsize=8)
                axx.set_xticks([]), axx.set_yticks([])
        fig.suptitle("Heatmaps (route frame; stops = white, true person = cyan star): map only vs Wi-Fi vs shuffled Wi-Fi", fontsize=9)
        fig.tight_layout()
        fig.savefig(fig_dir / "heatmaps_map_vs_wifi_vs_shuffled.png", dpi=120)
    print("figures in", fig_dir)


if __name__ == "__main__":
    {"observability": observability, "presence": presence, "spatial": spatial, "figures": figures}[sys.argv[1]]()
