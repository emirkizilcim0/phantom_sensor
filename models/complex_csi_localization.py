"""Does learned complex CSI locate people better than amplitude? Real-data feasibility (13 Dec 2026, CPU only).
Rules: slam_out/complex_csi/rules.txt. Models: models/complex_csi_net.py. Nothing is installed.

HALOC  one corridor (20 m), one walking person, 6 recordings: leave-one-recording-out (train 4, epoch on 1, test 1).
3DO    one through-wall room (about 4.5 x 2.6 m), walking / sitting / lying: train day 1 (official train), epoch on
       day-1 validation, test on day-1 test + days 2 and 3.
Both are SAME-ENVIRONMENT tests (the transmitter / receiver positions are not published, so no link geometry is used).

Per 1 s window (100 packets, raw I/Q in the Espressif layout): (x, y) at the window end (regression), coarse region
(4 classes: HALOC 5 m bins along the corridor; 3DO quadrants split at the training medians) and movement direction
along x (windows moving > 0.15 m per s). Test windows do not overlap.

    python -m models.complex_csi_localization haloc     -> slam_out/complex_csi/loc_haloc.json
    python -m models.complex_csi_localization 3do       -> slam_out/complex_csi/loc_3do.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd
import torch
from torch import nn

from models.complex_csi_net import INVARIANT, build, nuisance, params

torch.set_num_threads(2)
D = Path("D:/Capstone Project Datasets/wifi_human_detection_datasets")
CACHE = Path("D:/kiroshi_cache/complex_csi")
OUT = Path("slam_out/complex_csi")
T, STRIDE_TR, MOVE = 100, 100, 0.15
SC = np.r_[np.arange(6, 32), np.arange(33, 59)]
KINDS = ("A", "A+", "B", "D", "C", "E")


# =========================================================================== data
def parse_complex(series):
    out = np.zeros((len(series), 52), np.complex64)
    for i, s in enumerate(series):
        b = np.array(s.strip()[1:-1].split(","), dtype=np.float32)
        out[i] = b[2 * SC + 1] + 1j * b[2 * SC]                  # Espressif: (imag 2k, real 2k+1)
    return out


def haloc(f):
    path = CACHE / f"haloc_{f}_cplx_v1.npz"
    if not path.is_file():
        t = pd.read_csv(D / f"HALOC/HALOC/HALOC/{f}.csv", usecols=["data", "local_timestamp", "x", "y"])
        ts = t.local_timestamp.to_numpy(np.int64)
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(path, h=parse_complex(t["data"]), x=t.x.to_numpy(np.float32), y=t.y.to_numpy(np.float32),
                 t=(np.r_[0, np.cumsum(np.diff(ts) % 2 ** 32)] / 1e6).astype(np.float32), layout="espressif")
    z = np.load(path)
    return dict(h=z["h"], xy=np.c_[z["x"], z["y"]], t=z["t"], name=f"HALOC_{f}", present=np.ones(len(z["h"]), bool))


def do3(seq):
    h = np.load(Path(seq.path) / "csiposreg_complex_espressif.npy")      # parsed in the Espressif layout
    t = pd.read_csv(Path(seq.path) / "csiposreg.csv", usecols=["x", "y", "class", "local_timestamp"])
    ts = t.local_timestamp.to_numpy(np.int64)
    n = min(len(h), len(t))
    return dict(h=h[:n], xy=np.c_[t.x, t.y][:n].astype(np.float32), name=f"3DO_d{seq.day}_{seq.kind}{seq.idx}",
                t=(np.r_[0, np.cumsum(np.diff(ts) % 2 ** 32)] / 1e6)[:n].astype(np.float32),
                present=(t["class"].to_numpy() > 0)[:n])


def windows(recs, stride):
    idx = []
    for r, rec in enumerate(recs):
        for end in range(T, len(rec["h"]) + 1, stride):
            if rec["present"][end - T:end].all():
                idx.append((r, end))
    return np.array(idx)


def labels(recs, idx, cuts):
    xy = np.stack([recs[r]["xy"][e - 1] for r, e in idx])
    dx = np.array([recs[r]["xy"][e - 1, 0] - recs[r]["xy"][e - T, 0] for r, e in idx])
    if cuts[0] == "bins":
        region = np.clip((xy[:, 0] // cuts[1]).astype(int), 0, 3)
    else:
        region = (xy[:, 0] > cuts[1]).astype(int) * 2 + (xy[:, 1] > cuts[2]).astype(int)
    d = np.where(np.abs(dx) > MOVE * T / 100, (dx > 0).astype(int), -1)
    return xy.astype(np.float32), region, d


def tensor_batch(recs, idx, scale):
    x = np.stack([recs[r]["h"][e - T:e] for r, e in idx]) / scale
    return torch.from_numpy(np.stack([x.real, x.imag], -1).astype(np.float32))       # [B, T, 52, 2]


# =========================================================================== training
EPOCHS = int(os.environ.get("CCL_EPOCHS", "10"))


def train_one(kind, recs, tr, va, cuts, seed=0, epochs=None, shuffle_labels=False):
    epochs = epochs or EPOCHS
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    scale = float(np.sqrt(np.mean([np.mean(np.abs(recs[r]["h"][e - T:e]) ** 2) for r, e in tr[::20]])))
    xy_tr, reg_tr, dir_tr = labels(recs, tr, cuts)
    if shuffle_labels:                                         # shuffled-CSI control: CSI no longer matches labels
        p = rng.permutation(len(tr))
        xy_tr, reg_tr, dir_tr = xy_tr[p], reg_tr[p], dir_tr[p]
    mu, sd = xy_tr.mean(0), xy_tr.std(0) + 1e-6
    xy_va, reg_va, dir_va = labels(recs, va, cuts)
    model = build(kind, 4, T)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    gen = torch.Generator().manual_seed(seed)

    def loss_of(out, xy, reg, d):
        l = nn.functional.smooth_l1_loss(out["xy"], torch.from_numpy((xy - mu) / sd))
        l = l + 0.5 * nn.functional.cross_entropy(out["region"], torch.from_numpy(reg))
        m = torch.from_numpy(d >= 0)
        if m.any():
            l = l + 0.3 * nn.functional.cross_entropy(out["dir"][m], torch.from_numpy(d[m.numpy()]))
        return l
    best = (np.inf, None, 0)
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(tr))
        for i in range(0, len(order), 64):
            b = order[i:i + 64]
            x = tensor_batch(recs, tr[b], scale)
            if kind in INVARIANT:
                xa = nuisance(x, gen)
                out = model(xa)
                l = loss_of(out, xy_tr[b], reg_tr[b], dir_tr[b])
                e2 = model.encode(nuisance(x, gen))               # consistency: same window, other nuisances
                l = l + 0.1 * nn.functional.mse_loss(model.encode(xa), e2.detach())
            else:
                l = loss_of(model(x), xy_tr[b], reg_tr[b], dir_tr[b])
            opt.zero_grad()
            l.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([loss_of(model(tensor_batch(recs, va[i:i + 256], scale)), xy_va[i:i + 256],
                                        reg_va[i:i + 256], dir_va[i:i + 256]).item() for i in range(0, len(va), 256)]))
        if vl < best[0]:
            best = (vl, {k: v.clone() for k, v in model.state_dict().items()}, ep + 1)
    model.load_state_dict(best[1])
    model.eval()
    return model, dict(scale=scale, mu=mu, sd=sd, epoch=best[2], params=params(model))


@torch.no_grad()
def predict(model, cfg, recs, idx):
    xy, reg, dr = [], [], []
    for i in range(0, len(idx), 256):
        o = model(tensor_batch(recs, idx[i:i + 256], cfg["scale"]))
        xy.append(o["xy"].numpy() * cfg["sd"] + cfg["mu"])
        reg.append(o["region"].argmax(-1).numpy())
        dr.append(o["dir"].argmax(-1).numpy())
    return np.concatenate(xy), np.concatenate(reg), np.concatenate(dr)


def baselines(recs, tr, te, cuts):
    """Median / majority; recording-time only; motion-intensity only (gradient boosting)."""
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    xy_tr, reg_tr, dir_tr = labels(recs, tr, cuts)
    out = {"median / majority": (np.repeat(np.median(xy_tr, 0)[None], len(te), 0),
                                 np.full(len(te), np.bincount(reg_tr).argmax()),
                                 np.full(len(te), np.bincount(dir_tr[dir_tr >= 0]).argmax()))}

    def feat_time(idx):
        return np.array([[recs[r]["t"][e - 1] / max(recs[r]["t"][-1], 1e-6)] for r, e in idx])

    def feat_motion(idx):
        return np.array([[float(np.abs(recs[r]["h"][e - T:e]).std(0).mean() / (np.abs(recs[r]["h"][e - T:e]).mean() + 1e-9))]
                         for r, e in idx])
    for name, f in (("recording time only", feat_time), ("motion intensity only", feat_motion)):
        Xtr, Xte = f(tr), f(te)
        xy = np.stack([HistGradientBoostingRegressor(max_iter=200).fit(Xtr, xy_tr[:, k]).predict(Xte) for k in (0, 1)], 1)
        reg = HistGradientBoostingClassifier(max_iter=200).fit(Xtr, reg_tr).predict(Xte)
        m = dir_tr >= 0
        dr = HistGradientBoostingClassifier(max_iter=200).fit(Xtr[m], dir_tr[m]).predict(Xte)
        out[name] = (xy, reg, dr)
    return out


def metrics(pred, recs, te, cuts, corridor):
    xy_t, reg_t, dir_t = labels(recs, te, cuts)
    xy, reg, dr = pred
    err = np.abs(xy[:, 0] - xy_t[:, 0]) if corridor else np.linalg.norm(xy - xy_t, axis=1)
    bal = np.mean([np.mean(reg[reg_t == c] == c) for c in np.unique(reg_t)])
    m = dir_t >= 0
    return dict(median_err=float(np.median(err)), mean_err=float(err.mean()), p90_err=float(np.percentile(err, 90)),
                within_1m=float(np.mean(err <= 1)), within_2m=float(np.mean(err <= 2)), within_3m=float(np.mean(err <= 3)),
                region_bal_acc=float(bal), direction_acc=float(np.mean(dr[m] == dir_t[m])) if m.any() else None,
                n=int(len(te))), err, (reg == reg_t)


def run_split(recs, tr_r, va_r, te_r, cuts, corridor, kinds, seed=0):
    tr, va, te = (windows([recs[i] for i in rr], s) for rr, s in ((tr_r, STRIDE_TR), (va_r, T), (te_r, T)))
    # re-index windows to the global record list
    def glob(rr, w):
        return np.c_[np.array(rr)[w[:, 0]], w[:, 1]]
    tr, va, te = glob(tr_r, tr), glob(va_r, va), glob(te_r, te)
    res, per_rec = {}, {}
    rec_of = te[:, 0]
    cut = (cuts[0], *cuts[1](recs, tr)) if callable(cuts[1]) else cuts
    for name, pred in baselines(recs, tr, te, cut).items():
        res[name], e, ok = metrics(pred, recs, te, cut, corridor)
        print(f"   {name:18s} median {res[name]['median_err']:.3f} region {res[name]['region_bal_acc']:.3f}", flush=True)
        per_rec[name] = {int(r): (float(np.median(e[rec_of == r])), float(np.mean(ok[rec_of == r]))) for r in np.unique(rec_of)}
    for kind in list(kinds) + ["shuffled CSI (A)"]:
        t0 = time.time()
        k = "A" if kind.startswith("shuffled") else kind
        model, cfg = train_one(k, recs, tr, va, cut, seed=seed, shuffle_labels=kind.startswith("shuffled"))
        res[kind], e, ok = metrics(predict(model, cfg, recs, te), recs, te, cut, corridor)
        res[kind].update(params=cfg["params"], epoch=cfg["epoch"], seconds=round(time.time() - t0, 1))
        per_rec[kind] = {int(r): (float(np.median(e[rec_of == r])), float(np.mean(ok[rec_of == r]))) for r in np.unique(rec_of)}
        print(f"   {kind:18s} " + json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in res[kind].items()}),
              flush=True)
    return res, per_rec


def medians_3do(recs, tr):
    xy = np.stack([recs[r]["xy"][e - 1] for r, e in tr])
    return float(np.median(xy[:, 0])), float(np.median(xy[:, 1]))


def paired(per_folds, a, b, boot=2000, seed=0):
    """Paired differences between models a and b over independent recordings (median error, region accuracy)."""
    rng = np.random.default_rng(seed)
    keys = [k for k in per_folds[a] if k in per_folds[b]]
    de = np.array([per_folds[b][k][0] - per_folds[a][k][0] for k in keys])           # >0: a has lower error
    rel = np.array([(per_folds[b][k][0] - per_folds[a][k][0]) / max(per_folds[b][k][0], 1e-6) for k in keys])
    dacc = np.array([per_folds[a][k][1] - per_folds[b][k][1] for k in keys])
    bs = lambda v: [float(np.quantile([rng.choice(v, len(v)).mean() for _ in range(boot)], q)) for q in (0.025, 0.975)]
    return dict(recordings=len(keys), err_reduction_m=float(de.mean()), err_reduction_rel=float(rel.mean()),
                err_reduction_rel_ci95=bs(rel), region_acc_gain=float(dacc.mean()), region_acc_gain_ci95=bs(dacc),
                recordings_a_better=int((de > 0).sum()))


def run_haloc(kinds):
    recs = [haloc(str(f)) for f in range(6)]
    folds, per = {}, {}
    for f in range(6):
        print(f"HALOC fold: test {f}", flush=True)
        res, pr = run_split(recs, [i for i in range(6) if i not in (f, (f + 1) % 6)], [(f + 1) % 6], [f],
                            ("bins", 5.0), True, kinds)
        folds[f] = res
        for name, v in pr.items():
            per.setdefault(name, {}).update(v)
    return folds, per


def run_3do(kinds):
    from models.csi_datasets import find_sequences, official_split
    split = official_split(find_sequences(str(D / "3DO/3DO/3DO")))
    tr_s = [s for s in split["train"] if s.kind != "b"]
    va_s = [s for s in split["val"] if s.kind != "b"]
    te_s = [s for s in split["test_d1"] + split["test_d2"] + split["test_d3"] if s.kind != "b"]
    recs = [do3(s) for s in tr_s + va_s + te_s]
    n1, n2 = len(tr_s), len(tr_s) + len(va_s)
    res, per = run_split(recs, list(range(n1)), list(range(n1, n2)), list(range(n2, len(recs))),
                         ("quad", medians_3do), False, kinds)
    return {"test": res}, per


def main():
    which = sys.argv[1]
    kinds = sys.argv[2].split(",") if len(sys.argv) > 2 else KINDS
    OUT.mkdir(parents=True, exist_ok=True)
    folds, per = run_haloc(kinds) if which == "haloc" else run_3do(kinds)
    names = list(per)
    summary = {n: {m: float(np.mean([folds[f][n][m] for f in folds if folds[f][n].get(m) is not None]))
                   for m in ("median_err", "mean_err", "p90_err", "within_1m", "within_2m", "within_3m", "region_bal_acc",
                             "direction_acc") if any(folds[f][n].get(m) is not None for f in folds)} for n in names}
    complex_kinds = [k for k in ("B", "D", "C", "E") if k in per]
    comparisons = {f"{k} vs A": paired(per, k, "A") for k in complex_kinds}
    comparisons.update({f"{k} vs A+": paired(per, k, "A+") for k in complex_kinds if "A+" in per})
    comparisons["A vs shuffled"] = paired(per, "A", "shuffled CSI (A)")
    out = dict(dataset=which, rules="slam_out/complex_csi/rules.txt", folds=folds, summary=summary,
               comparisons=comparisons, per_recording=per)
    (OUT / f"loc_{which}.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(dict(summary=summary, comparisons=comparisons), indent=1, default=float))


if __name__ == "__main__":
    main()
