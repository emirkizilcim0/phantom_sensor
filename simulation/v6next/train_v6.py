"""V6-next trainer with full training diagnostics (CPU or GPU). Used now for the CPU synthetic physical-cue control
(D3); the same loop takes rendered datasets through the `Dataset` interface (clean(i), context(idx), target, ...).

    python simulation/v6next/train_v6.py synth --model v6|e2 --P 32 --level 1.0 [--use-csi 0] --tag NAME

Saves (per run) under slam_out/v6_next/05_localization/d3_synth/<tag>/:
  config.json (incl. code + dataset hashes, seeds), curves.jsonl (every 50 steps: train loss, val error, CSI-removed
  and map-removed val error, swap sensitivity, CSI-encoder gradient norm, prediction spread, entropy),
  predictions.npz (test + held-out-position + val predictions), result.json;
checkpoints (init, steps 50/100/200/300/500/700/1000, best, final + optimizer state) under
D:/kiroshi_cache/v6_next/ckpt/<tag>/ with SHA-256 in config.json.
Selection uses the validation clusters only; the test clusters are evaluated once at the end.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import torch  # noqa: E402

import model_v6 as M  # noqa: E402

OUT = ROOT / "slam_out/v6_next/05_localization/d3_synth"
CKPT = Path("D:/kiroshi_cache/v6_next/ckpt")
MAPS = Path("D:/kiroshi_cache/v6_e1/stage1_features/maps_cell150mm.npz")
SAVE_AT = {0, 50, 100, 200, 300, 500, 700, 1000}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Inputs:
    """Turns dataset rows into network inputs: clean CFR -> ESP32 impairment port -> 25 Hz -> AM1."""

    def __init__(self, ds, maps):
        self.ds, self.maps = ds, maps

    def csi(self, idx, gen):
        import e15_lab as L
        from e20_lab import dyn
        h = torch.as_tensor(np.stack([self.ds.clean(i) for i in idx]))
        B = h.shape[0]
        a = L.impair_t(h.reshape(B * 3, 1000, 52), gen).reshape(B, 3, 1000, 52)
        return dyn(a.reshape(B, 3, 250, 4, 52).mean(3))

    def ctx(self, idx, kind, tx_known=True):
        S, TX, TE, rooms = self.ds.context(idx)
        S, TX, TE = (torch.as_tensor(a) for a in (S, TX, TE))
        maps = torch.as_tensor(np.stack([self.maps[r] for r in rooms])).float()
        if kind == "e2":
            geo = torch.cat([S / 5.0, TX[:, None].expand(-1, 3, 2) / 5.0, TE[..., None] / 60.0], -1)
        else:
            k = torch.full((len(idx), 3, 1), 1.0 if tx_known else 0.0)
            geo = torch.cat([S, TX[:, None].expand(-1, 3, 2) * k, k, TE[..., None] / 60.0], -1)
        return geo, maps


def e2_xy_grid():
    from e1_data import cell_centres
    return torch.as_tensor(cell_centres()).float()


def forward(net, kind, x, geo, maps, drop_csi=False, drop_map=False):
    """Returns dict(xy, p) for both model kinds. drop_* are ablations at evaluation."""
    if kind == "e2":
        if drop_csi:
            x = torch.ones_like(x)                                          # = E2 'map_only' variant input
        if drop_map:
            maps = torch.zeros_like(maps)
        lo = net(x, geo, maps)
        p = torch.softmax(lo, -1)
        return dict(logits=lo, p=p, xy=p @ e2_xy_grid())
    B = x.shape[0]
    dc = torch.full((B,), bool(drop_csi)) if drop_csi else None
    dm = torch.full((B,), bool(drop_map)) if drop_map else None
    return net(x, geo, maps, drop_csi=dc, drop_map=dm)


def loss_of(kind, out, xy):
    if kind == "e2":
        from e1_data import to_cell
        cell = torch.as_tensor(to_cell(xy.numpy())).long().clamp_min(0)
        return torch.nn.functional.cross_entropy(out["logits"], cell)
    return M.loss_fn(out, xy)[0]


def within_link_donors(ds, idx, rng):
    lk = ds.link_of[idx]
    out = np.empty(len(idx), int)
    for j, i in enumerate(idx):
        c = idx[(lk == lk[j]) & (idx != i)]
        out[j] = rng.choice(c) if len(c) else i
    return out


@torch.no_grad()
def evaluate(net, kind, inp, ds, idx, seed, swap=True):
    net.eval()
    g = lambda: torch.Generator().manual_seed(seed)
    x = inp.csi(idx, g())
    geo, maps = inp.ctx(idx, kind)
    T = torch.as_tensor(ds.target[idx])
    o = forward(net, kind, x, geo, maps)
    oc = forward(net, kind, x, geo, maps, drop_csi=True)
    om = forward(net, kind, x, geo, maps, drop_map=True)
    err = (o["xy"] - T).norm(dim=-1).numpy()
    r = dict(err=err, xy=o["xy"].numpy(), err_csi_removed=(oc["xy"] - T).norm(dim=-1).numpy(),
             err_map_removed=(om["xy"] - T).norm(dim=-1).numpy())
    p = o["p"]
    r["entropy"] = float((-(p * torch.log(p + 1e-12)).sum(-1)).median())
    lk = ds.link_of[idx]
    r["spread_within_link"] = float(np.median([o["xy"].numpy()[lk == l].std(0).mean() for l in np.unique(lk) if (lk == l).sum() > 1]))
    if swap:
        don = within_link_donors(ds, idx, np.random.default_rng(seed + 5))
        xs = inp.csi(don, g())                                              # donor CSI, own context
        osw = forward(net, kind, xs, geo, maps)
        Td = torch.as_tensor(ds.target[don])
        shift = (osw["xy"] - o["xy"]).norm(dim=-1)
        toward = ((osw["xy"] - Td).norm(dim=-1) < (o["xy"] - Td).norm(dim=-1)).float()
        sep = (Td - T).norm(dim=-1)
        ok = sep > 0.05
        r["swap"] = dict(mean_shift_m=float(shift[ok].mean()), median_shift_m=float(shift[ok].median()),
                         toward_donor=float(toward[ok].mean()), mean_true_separation_m=float(sep[ok].mean()),
                         err_change_vs_donor_m=float(((osw["xy"] - Td).norm(dim=-1) - (o["xy"] - Td).norm(dim=-1))[ok].mean()))
    return r


def summ(err):
    err = np.asarray(err)
    return dict(n=int(len(err)), median=float(np.median(err)), mean=float(np.mean(err)), p90=float(np.quantile(err, .9)),
                within_0_5=float((err < 0.5).mean()), within_1=float((err < 1).mean()), within_2=float((err < 2).mean()))


def train(ds, maps, kind, tag, steps=1000, batch=32, lr=2e-3, seed=0, use_csi=True, mod_drop=True, test_fold=0, val_fold=1,
          threads=5, extra=None):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    out = OUT / tag
    out.mkdir(parents=True, exist_ok=True)
    ck = CKPT / tag
    ck.mkdir(parents=True, exist_ok=True)
    te = np.flatnonzero(ds.fold == test_fold)
    va = np.flatnonzero((ds.fold == val_fold) & ~ds.heldout_position)
    trall = np.flatnonzero((ds.fold != test_fold) & (ds.fold != val_fold))
    tr, ho = trall[~ds.heldout_position[trall]], trall[ds.heldout_position[trall]]
    te = te[~ds.heldout_position[te]]
    assert not set(ds.cluster[tr]) & set(ds.cluster[te]) and not set(ds.cluster[tr]) & set(ds.cluster[va])
    if kind == "e2":
        import e2p_lab as E
        net = E.build("heat")
    else:
        net = M.V6Loc(use_csi=use_csi)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    inp = Inputs(ds, maps)
    rng = np.random.default_rng([seed, 16])
    gen = torch.Generator().manual_seed(seed * 1_000_003 + 3)
    cfg = dict(kind=kind, tag=tag, steps=steps, batch=batch, lr=lr, seed=seed, use_csi=use_csi, mod_drop=mod_drop, test_fold=test_fold,
               val_fold=val_fold, n_train=int(len(tr)), n_val=int(len(va)), n_test=int(len(te)), n_heldout_pos=int(len(ho)),
               code_sha256={f: sha(ROOT / "simulation/v6next" / f) for f in ("model_v6.py", "train_v6.py", "synth_cue.py")},
               maps_sha256=sha(MAPS), n_params=int(sum(p.numel() for p in net.parameters())), **(extra or {}))
    hashes = {}

    def save(name):
        f = ck / f"{name}.pt"
        torch.save(dict(state=net.state_dict(), opt=opt.state_dict(), step=step, cfg=cfg), f)
        hashes[name] = sha(f)

    curves = open(out / "curves.jsonl", "w")
    best, step, t0 = 1e9, 0, time.time()
    save("init")
    va_sub = va[np.random.default_rng(7).permutation(len(va))[:192]]
    for step in range(1, steps + 1):
        net.train()
        idx = tr[rng.choice(len(tr), batch, replace=len(tr) < batch)]
        x = inp.csi(idx, gen)
        geo, mp = inp.ctx(idx, kind)
        xy = torch.as_tensor(ds.target[idx])
        if kind == "v6" and mod_drop:
            r = torch.rand(batch, generator=gen)
            o = net(x, geo, mp, drop_csi=r < 0.15, drop_map=(r >= 0.15) & (r < 0.45))
        else:
            o = forward(net, kind, x, geo, mp)
        loss = loss_of(kind, o, xy)
        opt.zero_grad()
        loss.backward()
        pre = ("csi.",) if kind == "v6" else ("sub", "t.", "n.", "att", "out", "film")
        gcsi = sum(float((p.grad ** 2).sum()) for n, p in net.named_parameters() if p.grad is not None and n.startswith(pre)) ** 0.5
        gall = sum(float((p.grad ** 2).sum()) for p in net.parameters() if p.grad is not None) ** 0.5
        opt.step()
        sched.step()
        if step % 50 == 0:
            v = evaluate(net, kind, inp, ds, va_sub, 8_000_000)
            rec = dict(step=step, train_loss=float(loss.detach()), val_median=float(np.median(v["err"])), val_csi_removed=float(np.median(v["err_csi_removed"])),
                       val_map_removed=float(np.median(v["err_map_removed"])), swap=v["swap"], grad_csi=gcsi, grad_all=gall,
                       spread=v["spread_within_link"], entropy=v["entropy"], s=round(time.time() - t0, 1))
            curves.write(json.dumps(rec) + "\n")
            curves.flush()
            if rec["val_median"] < best:
                best = rec["val_median"]
                save("best")
            print(tag, step, f"val {rec['val_median']:.2f} csi-removed {rec['val_csi_removed']:.2f} map-removed {rec['val_map_removed']:.2f}",
                  f"swap toward {v['swap']['toward_donor']:.2f} shift {v['swap']['mean_shift_m']:.3f}", f"({rec['s']:.0f} s)", flush=True)
        if step in SAVE_AT:
            save(f"step{step}")
    save("final")
    # final evaluation with the validation-selected checkpoint; the test set is touched here only
    net.load_state_dict(torch.load(ck / "best.pt", weights_only=False)["state"])
    res = dict(config=cfg, best_val_median=best, ckpt_sha256=hashes)
    preds = {}
    for name, idx, seed_e in (("test_unseen_clusters", te, 9_000_000), ("heldout_positions_train_rooms", ho, 9_100_000), ("val", va, 9_200_000)):
        if len(idx) == 0:
            continue
        e = evaluate(net, kind, inp, ds, idx, seed_e)
        res[name] = dict(full=summ(e["err"]), csi_removed=summ(e["err_csi_removed"]), map_removed=summ(e["err_map_removed"]),
                         swap=e["swap"], spread=e["spread_within_link"], entropy=e["entropy"])
        preds[f"{name}/idx"], preds[f"{name}/xy"], preds[f"{name}/err"] = idx, e["xy"], e["err"]
        preds[f"{name}/err_csi_removed"] = e["err_csi_removed"]
    # non-learned references on the test clusters (diagnostic): route centre, training-target mean per hidden side
    T = ds.target
    res["baselines_test"] = dict(route_centre=summ(np.linalg.norm(T[te], axis=1)))
    sgn = np.sign(T[:, 1])
    prior = {s: T[tr][sgn[tr] == s].mean(0) for s in (-1.0, 1.0)}
    res["baselines_test"]["train_prior_per_hidden_side_ORACLE_SIDE"] = summ(np.linalg.norm(T[te] - np.stack([prior[s] for s in sgn[te]]), axis=1))
    np.savez_compressed(out / "predictions.npz", **preds)
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(tag, "TEST", json.dumps(res["test_unseen_clusters"]["full"]), "csi-removed", res["test_unseen_clusters"]["csi_removed"]["median"], flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["synth"])
    ap.add_argument("--model", default="v6", choices=["v6", "e2"])
    ap.add_argument("--P", type=int, default=32)
    ap.add_argument("--level", type=float, default=1.0)
    ap.add_argument("--use-csi", type=int, default=1)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    import synth_cue as S
    links = S.load_links()
    ds = S.SynthSet(links, a.P, seed=2026, level=a.level, extra_test_positions=4)
    maps = dict(np.load(MAPS))
    lv = [ds.level_db(i) for i in range(0, len(ds.rows), max(1, len(ds.rows) // 150))]
    train(ds, maps, a.model, a.tag, steps=a.steps, use_csi=bool(a.use_csi), threads=a.threads,
          extra=dict(dataset="synthetic physical cue (control)", P=a.P, level=a.level, position_seed=2026,
                     person_dynamic_level_dB=dict(median=float(np.median(lv)), p10=float(np.quantile(lv, .1)), p90=float(np.quantile(lv, .9)))))


if __name__ == "__main__":
    main()
