"""Pilot v2 CPU evaluation (frozen in PROTOCOL_v2 / DECISION_RULES before real data).

    python -m scripts.real_esp32_v2.evaluate --study D:/kiroshi_study_v2 --dataset main --out results_main [--epochs 200]

Primary model (learned; no handcrafted localization, no physics layer, no teacher): a compact shared per-stop CSI encoder
(AM1 dynamic stream -> 1x1 subcarrier mixing -> 2 temporal convolutions -> mean/std pooling -> 24-d) + a small map encoder
on the causal online occupancy maps + measured stop poses (x, y, cos, sin) [+ Tx pose only with --tx-known] -> learned
fusion MLP -> continuous route-frame (x, y). Training-only normalisation; epoch chosen on an inner validation split of the
TRAINING data only, then retrained on train+val for that many epochs. Seeds fixed. One decision per complete mission.

Analyses (occupied trials = conditional localization; negatives reported separately):
  repeatability  hold out one repetition block per room (familiar positions)
  lopo           PRIMARY: leave one physical position out per room (all activities/routes/blocks/retries of that mark)
  swap           leave the 4 frozen position PAIRS out; matched within-pair CSI swap with fixed robot context
  transfer       train/select on one room, test the other untouched; both directions, frozen before viewing either
Controls: geometry+map only (CSI zeroed), CSI only, matched shuffled CSI, training-position prior, route centre,
metadata-only leakage check (block/activity/route/disturbance/order -> position; must not beat the prior).
"""
from __future__ import annotations

import argparse, json, time
from pathlib import Path
import numpy as np

from .common import read_json, write_json

EPOCHS, BATCH, LR, WD, SEED = 200, 16, 1e-3, 1e-3, 0


class LeakError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ data
def dyn_np(amp):
    x = np.log(np.maximum(amp.astype(np.float32), 1e-3))
    x = x - np.median(x.reshape(*x.shape[:-2], -1), -1)[..., None, None]
    d = x - x.mean(-2, keepdims=True)
    noise = np.median(np.abs(np.diff(d, axis=-2)).reshape(*d.shape[:-2], -1), -1)[..., None, None] + 1e-6
    return np.clip(d / noise, -30, 30).astype(np.float32)


def load(study, name):
    d = Path(study) / "dataset" / name
    X = dict(np.load(d / "inputs.npz", allow_pickle=False))
    lab = read_json(d / "labels.json")
    th = X["stop_poses"][..., 2]
    X["geo"] = np.concatenate([X["stop_poses"][..., :2], np.cos(th)[..., None], np.sin(th)[..., None]], -1).astype(np.float32)
    X["dyn"] = dyn_np(X["amp"])
    X["tx"] = (X["tx_route"] if bool(X["tx_known"]) else np.zeros_like(X["tx_route"])).astype(np.float32)
    X["tx"] = np.nan_to_num(X["tx"])
    return X, lab


def check_split(lab, tr, va, te, analysis):
    """Raise LeakError if any test unit (position / block / room) appears in training or validation."""
    s = [set(map(int, v)) for v in (tr, va, te)]
    if s[0] & s[2] or s[1] & s[2] or s[0] & s[1]:
        raise LeakError("sample overlap between partitions")
    key = {"lopo": lambda i: (lab[i]["room"], lab[i]["position"]), "swap": lambda i: (lab[i]["room"], lab[i]["position"]),
           "repeatability": lambda i: (lab[i]["room"], lab[i]["block"]), "transfer": lambda i: lab[i]["room"]}[analysis]
    test_units = {key(i) for i in te}
    if test_units & {key(i) for i in list(tr) + list(va)}:
        raise LeakError(f"{analysis}: test unit also in training/validation: {sorted(test_units & {key(i) for i in list(tr) + list(va)})[:3]}")


# ------------------------------------------------------------------------------------------------ model
def build():
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.csi = nn.Sequential(nn.Conv1d(52, 16, 1), nn.GELU(), nn.Conv1d(16, 24, 5, padding=2), nn.GELU(),
                                     nn.Conv1d(24, 24, 5, padding=4, dilation=2), nn.GELU())
            self.csi_out = nn.Linear(48, 24)
            self.map = nn.Sequential(nn.Conv2d(3, 8, 5, stride=4, padding=2), nn.GELU(), nn.Conv2d(8, 8, 3, stride=2, padding=1), nn.GELU())
            self.map_out = nn.Linear(16, 16)
            self.head = nn.Sequential(nn.Linear(3 * (24 + 4 + 16) + 2, 64), nn.GELU(), nn.Linear(64, 2))

        def forward(self, dyn, geo, maps, tx):
            B = dyn.shape[0]
            h = self.csi(dyn.reshape(B * 3, 250, 52).transpose(1, 2))
            e = self.csi_out(torch.cat([h.mean(-1), h.std(-1)], -1)).reshape(B, 3, 24)
            m = self.map(maps.reshape(B * 3, 3, 64, 64))
            me = self.map_out(torch.cat([m.mean((2, 3)), m.amax((2, 3))], -1)).reshape(B, 3, 16)
            return self.head(torch.cat([torch.cat([e, geo, me], -1).reshape(B, -1), tx], -1))
    return Net()


def tensors(X, idx, variant, csi_from=None, norm=None):
    import torch
    src = idx if csi_from is None else csi_from
    dyn = X["dyn"][src].copy(); geo = X["geo"][idx].copy(); maps = X["maps"][idx].astype(np.float32); tx = X["tx"][idx].copy()
    if variant == "geomap":
        dyn[:] = 0
    if variant == "csi_only":
        geo[:] = 0; maps[:] = 0; tx[:] = 0
    if variant == "no_tx":
        tx[:] = 0
    if norm is not None:
        geo = (geo - norm["gm"]) / norm["gs"]; tx = (tx - norm["tm"]) / norm["ts"]
        if variant == "csi_only":
            geo[:] = 0; tx[:] = 0
    T = lambda a: torch.as_tensor(a)
    return T(dyn), T(geo), T(maps), T(tx)


def fit(X, lab, tr, va, variant, epochs, donors_tr=None, donors_va=None):
    """Select the epoch on (tr -> va), then retrain on tr+va for that many epochs. Returns model, norm, curves, epoch."""
    import torch
    Y = np.array([l["target"] for l in lab], np.float32)

    def run(train, val, n_ep, d_tr, d_va):
        torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
        norm = dict(gm=X["geo"][train].mean(0), gs=X["geo"][train].std(0) + 1e-3, tm=X["tx"][train].mean(0), ts=X["tx"][train].std(0) + 1e-3,
                    ym=Y[train].mean(0))
        net = build(); opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
        Ttr = tensors(X, train, variant, d_tr, norm); ytr = torch.as_tensor(Y[train] - norm["ym"])
        Tva = tensors(X, val, variant, d_va, norm) if val is not None and len(val) else None
        yva = torch.as_tensor(Y[val] - norm["ym"]) if Tva is not None else None
        curve, best = [], (1e9, 0)
        for ep in range(n_ep):
            net.train()
            for b in np.array_split(rng.permutation(len(train)), max(1, len(train) // BATCH)):
                loss = torch.nn.functional.smooth_l1_loss(net(*[t[b] for t in Ttr]), ytr[b])
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                tl = float(torch.nn.functional.smooth_l1_loss(net(*Ttr), ytr))
                vl = float(torch.nn.functional.smooth_l1_loss(net(*Tva), yva)) if Tva is not None else None
            curve.append((tl, vl))
            if vl is not None and vl < best[0]:
                best = (vl, ep + 1)
        return net, norm, curve, best[1]
    _, _, curve_sel, e_star = run(tr, va, epochs, donors_tr, donors_va)
    full = np.r_[tr, va]
    d_full = None if donors_tr is None else np.r_[donors_tr, donors_va]
    net, norm, curve_fin, _ = run(full, None, max(e_star, 1), d_full, None)
    return net, norm, dict(selection=curve_sel, final=curve_fin), e_star


def predict(net, X, idx, variant, norm, csi_from=None):
    import torch
    net.eval()
    with torch.no_grad():
        return net(*tensors(X, idx, variant, csi_from, norm)).numpy() + norm["ym"]


def donors_matched(lab, idx, pool, rng):
    """Shuffled-CSI donors: same room, DIFFERENT position, same activity & route when available (pool = allowed donors)."""
    out = []
    for i in idx:
        c = [j for j in pool if lab[j]["room"] == lab[i]["room"] and lab[j]["position"] != lab[i]["position"]]
        cm = [j for j in c if lab[j]["activity"] == lab[i]["activity"] and lab[j]["route"] == lab[i]["route"]]
        out.append(rng.choice(cm or c))
    return np.array(out)


# ------------------------------------------------------------------------------------------------ metrics
def boot_positions(units, fn, B=5000, seed=1):
    rng = np.random.default_rng(seed)
    uc = np.unique(units); ix = {u: np.flatnonzero(units == u) for u in uc}
    est = fn(np.arange(len(units)))
    bs = np.array([fn(np.concatenate([ix[u] for u in rng.choice(uc, len(uc))])) for _ in range(B)])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return dict(estimate=float(est), ci95=[float(lo), float(hi)], units=int(len(uc)))


def summarize(pred, tgt):
    e = np.linalg.norm(pred - tgt, axis=1)
    return dict(n=int(len(e)), median_m=float(np.median(e)), p90_m=float(np.percentile(e, 90)), within_1m=float((e <= 1).mean()),
                within_2m=float((e <= 2).mean()), along_abs_median=float(np.median(np.abs(pred[:, 0] - tgt[:, 0]))),
                perp_abs_median=float(np.median(np.abs(pred[:, 1] - tgt[:, 1])))), e


def inside_hull(p, pts):
    """Diagnostic only: is p inside the convex hull of pts (2D)?"""
    from scipy.spatial import Delaunay
    try:
        return bool(Delaunay(pts).find_simplex(p) >= 0)
    except Exception:
        return False


# ------------------------------------------------------------------------------------------------ analyses
def occupied(lab, room):
    return np.array([i for i, l in enumerate(lab) if l["room"] == room and l["kind"] == "occupied"])


def analysis_lopo(X, lab, room, epochs, variants):
    occ = occupied(lab, room)
    marks = [f"P{k}" for k in range(1, 9)]
    pos = np.array([lab[i]["position"] for i in occ])
    Y = np.array([l["target"] for l in lab], np.float32)
    res = {v: dict(pred=np.zeros((len(occ), 2)), epochs=[], curves=[]) for v in variants}
    prior = np.zeros((len(occ), 2)); hull = {}
    rng = np.random.default_rng(SEED)
    for k, m in enumerate(marks):
        te = occ[pos == m]; vm = marks[(k + 1) % 8]
        va = occ[pos == vm]; tr = occ[(pos != m) & (pos != vm)]
        check_split(lab, tr, va, te, "lopo")
        prior[pos == m] = Y[np.r_[tr, va]].mean(0)
        tr_pts = np.unique(Y[np.r_[tr, va]], axis=0)
        hull[m] = inside_hull(Y[te[0]], tr_pts)
        for v in variants:
            dtr = dva = dte = None
            if v == "shuffled_csi":
                dtr, dva = donors_matched(lab, tr, tr, rng), donors_matched(lab, va, tr, rng)
                dte = donors_matched(lab, te, np.r_[tr, va], rng)      # donors never from the test mark
            net, norm, curves, e_star = fit(X, lab, tr, va, v, epochs, dtr, dva)
            res[v]["pred"][pos == m] = predict(net, X, te, v, norm, dte)
            res[v]["epochs"].append(e_star); res[v]["curves"].append(curves)
    tgt = Y[occ]
    out = dict(room=room, n=int(len(occ)), inside_training_hull=hull, models={}, baselines={})
    E = {}
    for v in variants:
        out["models"][v], E[v] = summarize(res[v]["pred"], tgt)
        out["models"][v]["selected_epochs"] = res[v]["epochs"]
        out["models"][v]["final_train_loss"] = [c["final"][-1][0] for c in res[v]["curves"]]
        out["models"][v]["per_mark_median_m"] = {m: float(np.median(E[v][pos == m])) for m in marks}
    out["baselines"]["training_position_prior"], E["training_position_prior"] = summarize(prior, tgt)
    out["baselines"]["route_centre"], E["route_centre"] = summarize(np.zeros_like(tgt), tgt)
    return out, E, pos


def analysis_metadata_only(lab, room):
    """Leakage check: ridge regression from design metadata (block, activity, route, disturbance, plan order) to position,
    leave-one-position-out. With a properly randomized plan it must not beat the training-position prior."""
    occ = occupied(lab, room)
    pos = np.array([lab[i]["position"] for i in occ]); Y = np.array([lab[i]["target"] for i in occ], float)
    feats = np.array([[lab[i]["block"], lab[i]["activity"] == "B", lab[i]["route"] == "L", lab[i]["disturbance"] == "fan",
                       lab[i]["disturbance"] == "passerby", int(lab[i]["trial"][1:])] for i in occ], float)
    pred = np.zeros_like(Y)
    for m in np.unique(pos):
        tr, te = pos != m, pos == m
        A = np.c_[feats[tr], np.ones(tr.sum())]; mu, sd = A.mean(0), A.std(0) + 1e-6; sd[-1] = 1; mu[-1] = 0
        W = np.linalg.solve(((A - mu) / sd).T @ ((A - mu) / sd) + 1.0 * np.eye(A.shape[1]), ((A - mu) / sd).T @ Y[tr])
        pred[te] = ((np.c_[feats[te], np.ones(te.sum())] - mu) / sd) @ W
    return summarize(pred, Y)[0]


def analysis_repeatability(X, lab, room, epochs):
    occ = occupied(lab, room); blk = np.array([lab[i]["block"] for i in occ]); Y = np.array([l["target"] for l in lab], np.float32)
    pred = {v: np.zeros((len(occ), 2)) for v in ("full", "geomap")}
    for b in sorted(set(blk)):
        te, va = occ[blk == b], occ[blk == (b % 3) + 1]; tr = occ[(blk != b) & (blk != (b % 3) + 1)]
        check_split(lab, tr, va, te, "repeatability")
        for v in pred:
            net, norm, _, _ = fit(X, lab, tr, va, v, epochs)
            pred[v][blk == b] = predict(net, X, te, v, norm)
    return {v: summarize(p, Y[occ])[0] for v, p in pred.items()}


def analysis_swap(X, lab, room, pairs, epochs):
    occ = occupied(lab, room); pos = np.array([lab[i]["position"] for i in occ]); Y = np.array([l["target"] for l in lab], np.float32)
    marks = [f"P{k}" for k in range(1, 9)]
    rows, relaxed = [], 0
    for a, b in pairs:
        te = occ[np.isin(pos, [a, b])]
        vm = next(m for m in marks if m not in (a, b))
        va = occ[pos == vm]; tr = occ[~np.isin(pos, [a, b, vm])]
        check_split(lab, tr, va, te, "swap")
        net, norm, _, _ = fit(X, lab, tr, va, "full", epochs)
        own = predict(net, X, te, "full", norm)
        don = []
        for i in te:                                   # matched donor at the OTHER held-out mark (never training/validation)
            other = b if lab[i]["position"] == a else a
            cand = [j for j in te if lab[j]["position"] == other]
            exact = [j for j in cand if all(lab[j][k] == lab[i][k] for k in ("activity", "route", "block", "disturbance"))]
            part = [j for j in cand if all(lab[j][k] == lab[i][k] for k in ("activity", "route", "block"))]
            pick = exact or part or [j for j in cand if lab[j]["activity"] == lab[i]["activity"] and lab[j]["route"] == lab[i]["route"]] or cand
            relaxed += not exact
            don.append(pick[0])
        don = np.array(don)
        sw = predict(net, X, te, "full", norm, csi_from=don)
        for k, i in enumerate(te):
            t_own, t_don = Y[i], Y[don[k]]
            rows.append(dict(pair=f"{a}-{b}", shift_m=float(np.linalg.norm(sw[k] - own[k])),
                             toward=bool(np.linalg.norm(sw[k] - t_don) < np.linalg.norm(own[k] - t_don) - 0.05),
                             err_own=float(np.linalg.norm(own[k] - t_own)), err_swapped_vs_own_target=float(np.linalg.norm(sw[k] - t_own)),
                             separation_m=float(np.linalg.norm(t_own - t_don))))
    pairs_lab = np.array([r["pair"] for r in rows]); tw = np.array([r["toward"] for r in rows], float)
    return dict(n=len(rows), relaxed_matches=relaxed, mean_shift_m=float(np.mean([r["shift_m"] for r in rows])),
                mean_true_separation_m=float(np.mean([r["separation_m"] for r in rows])),
                fraction_toward_donor=boot_positions(pairs_lab, lambda ix: tw[ix].mean()),
                jitter_threshold_m=0.05, rows=rows)


def analysis_transfer(X, lab, src, dst, epochs):
    tr_all = occupied(lab, src); te = occupied(lab, dst)
    blk = np.array([lab[i]["block"] for i in tr_all])
    va, tr = tr_all[blk == 3], tr_all[blk != 3]
    check_split(lab, tr, va, te, "transfer")
    Y = np.array([l["target"] for l in lab], np.float32)
    out = {}
    for v in ("full", "geomap", "csi_only"):
        net, norm, _, _ = fit(X, lab, tr, va, v, epochs)
        out[v], e = summarize(predict(net, X, te, v, norm), Y[te])
    out["route_centre"] = summarize(np.zeros((len(te), 2)), Y[te])[0]
    out["source_prior"] = summarize(np.repeat(Y[tr_all].mean(0, keepdims=True), len(te), 0), Y[te])[0]
    return out


def decision(per_room, swaps, target=0.30):
    """Frozen rule (DECISION_RULES.md). Per room: Delta = median error of the STRONGEST non-CSI baseline (geometry+map model,
    training-position prior, route centre) minus the full model's, with a position-cluster bootstrap 95% CI.
    POSITIVE spatial pilot: Delta >= 0.30 m and CI lower > 0 in BOTH rooms AND swap support in BOTH rooms (fraction toward
    donor > 0.5 with CI lower > 0.5 and mean shift >= 0.25 m). NO MEASURABLE GAIN: CI upper < 0.30 m in both rooms.
    Otherwise INCONCLUSIVE. Missing room / analysis -> INCONCLUSIVE."""
    rooms = {}
    for room, (E, pos) in per_room.items():
        base = {k: np.median(E[k]) for k in ("geomap", "training_position_prior", "route_centre") if k in E}
        strongest = min(base, key=base.get)
        d = boot_positions(pos, lambda ix: np.median(E[strongest][ix]) - np.median(E["full"][ix]))
        sw = swaps.get(room)
        swap_ok = bool(sw and sw["fraction_toward_donor"]["estimate"] > 0.5 and sw["fraction_toward_donor"]["ci95"][0] > 0.5
                       and sw["mean_shift_m"] >= 0.25)
        rooms[room] = dict(strongest_baseline=strongest, delta_median_error_m=d, swap_support=swap_ok,
                           room_pass=bool(d["estimate"] >= target and d["ci95"][0] > 0), room_no_gain=bool(d["ci95"][1] < target))
    if len(rooms) < 2:
        verdict = "INCONCLUSIVE (fewer than two rooms)"
    elif all(r["room_pass"] and r["swap_support"] for r in rooms.values()):
        verdict = "POSITIVE SPATIAL PILOT"
    elif all(r["room_no_gain"] for r in rooms.values()):
        verdict = "NO MEASURABLE GAIN"
    else:
        verdict = "INCONCLUSIVE"
    return dict(rooms=rooms, verdict=verdict, target_m=target)


def run_all(study, dataset, out, epochs=EPOCHS, rooms=None):
    X, lab = load(study, dataset)
    rooms = rooms or sorted({l["room"] for l in lab})
    tx_known = bool(X["tx_known"])
    variants = ["full", "geomap", "csi_only", "shuffled_csi"] + (["no_tx"] if tx_known else [])
    res = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), dataset=dataset, epochs_max=epochs, tx_known=tx_known, lopo={}, metadata_only={},
               repeatability={}, swap={}, transfer={}, negatives={r: int(sum(l["room"] == r and l["kind"] != "occupied" for l in lab)) for r in rooms},
               presence="PENDING: no validated presence checkpoint (B3c weights were never saved); not retrained in this phase")
    per_room, swaps = {}, {}
    plans = {r: read_json(Path(study) / "rooms" / r / "plan.json") for r in rooms}
    for r in rooms:
        res["lopo"][r], E, pos = analysis_lopo(X, lab, r, epochs, variants)
        per_room[r] = (E, pos)
        res["metadata_only"][r] = analysis_metadata_only(lab, r)
        res["repeatability"][r] = analysis_repeatability(X, lab, r, epochs)
        res["swap"][r] = swaps[r] = analysis_swap(X, lab, r, plans[r]["swap_pairs"], epochs)
    if len(rooms) >= 2:
        res["transfer"][f"{rooms[0]}->{rooms[1]}"] = analysis_transfer(X, lab, rooms[0], rooms[1], epochs)
        res["transfer"][f"{rooms[1]}->{rooms[0]}"] = analysis_transfer(X, lab, rooms[1], rooms[0], epochs)
    res["decision"] = decision(per_room, swaps)
    o = Path(study) / out
    o.mkdir(parents=True, exist_ok=False)
    write_json(o / "results.json", res)
    lines = [f"# Pilot v2 evaluation ({res['created']}, dataset {dataset})", "", f"**Decision: {res['decision']['verdict']}**", ""]
    for r in rooms:
        L = res["lopo"][r]
        lines.append(f"## {r}")
        lines.append("| model | median | P90 | within 1 m | within 2 m | along | perp |")
        lines.append("|---|---|---|---|---|---|---|")
        for k, m in list(L["models"].items()) + list(L["baselines"].items()):
            lines.append(f"| {k} | {m['median_m']:.2f} | {m['p90_m']:.2f} | {m['within_1m']:.2f} | {m['within_2m']:.2f} | {m['along_abs_median']:.2f} | {m['perp_abs_median']:.2f} |")
        dr = res["decision"]["rooms"][r]
        lines.append(f"\nDelta vs strongest non-CSI baseline ({dr['strongest_baseline']}): {dr['delta_median_error_m']['estimate']:+.2f} m "
                     f"(95% position-cluster CI {dr['delta_median_error_m']['ci95'][0]:+.2f} to {dr['delta_median_error_m']['ci95'][1]:+.2f}); "
                     f"swap toward donor {res['swap'][r]['fraction_toward_donor']['estimate']:.2f}, mean shift {res['swap'][r]['mean_shift_m']:.2f} m; "
                     f"metadata-only median {res['metadata_only'][r]['median_m']:.2f} m; repeatability full {res['repeatability'][r]['full']['median_m']:.2f} m\n")
    for k, v in res["transfer"].items():
        lines.append(f"Transfer {k}: full {v['full']['median_m']:.2f} m, geometry+map {v['geomap']['median_m']:.2f} m, route centre {v['route_centre']['median_m']:.2f} m")
    (o / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True); ap.add_argument("--dataset", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    a = ap.parse_args()
    run_all(a.study, a.dataset, a.out, a.epochs)


if __name__ == "__main__":
    main()
