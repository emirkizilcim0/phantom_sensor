"""V6-next Phase A, diagnostic D2 (CPU): what do the SAVED E2 position-pilot checkpoints use?

Only the best-validation checkpoints exist (`slam_out/v6/e2_pilots/checkpoints/*_fold{0..3}_seed0.pt`); intermediate
checkpoints were never saved, so nothing here claims to inspect them. Per fold, for B_heat_imp and MAPGEO_heat_imp:

  * variance of the broadcast CSI context hproj(s) between rooms vs within rooms (CSI-driven, same room);
  * how much the heatmap changes when s is replaced by its room mean (removes within-room CSI information) and when
    the CSI is replaced by another position's CSI of the same room (matched swap);
  * gradient norms of the loss w.r.t. CSI-encoder / map-encoder / head parameters, and input-gradient x input-std
    for the CSI and the map;
  * training vs test error and entropy of the saved predictions (runs/*.npz) at the selected checkpoint.

    python simulation/v6next/rc_checkpoints.py   -> slam_out/v6_next/01_root_cause/D2_checkpoints.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing")]
import torch  # noqa: E402
import e2p_lab as E  # noqa: E402

OUT = ROOT / "slam_out/v6_next/01_root_cause"
CK = ROOT / "slam_out/v6/e2_pilots/checkpoints"
RUNS = ROOT / "slam_out/v6/e2_pilots/runs"


class CtxCPU(E.Ctx):
    def __init__(self, D):
        T = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt)
        self.D, self.dev = D, "cpu"
        self.cfr = torch.as_tensor(D["cfr"])
        self.geo = torch.cat([T(D["stops"]) / 5.0, T(D["tx"])[:, None].expand(-1, 3, 2) / 5.0, T(D["t_end"])[..., None] / 60.0], -1)
        self.maps = T(D["maps"], torch.uint8)
        self.cell = torch.as_tensor(D["cell"])
        self.target = T(D["target"])
        self.XY = T(D["XY"])


def trunk(net, x, geo, maps):
    """Re-implementation of B2D.forward up to the GRU state (identical operations), returning s and map features."""
    F = torch.nn.functional
    B = x.shape[0]
    h = F.gelu(net.sub(x.reshape(B * 3, -1, 52).transpose(1, 2)))
    g = net.geo(geo.reshape(B * 3, 5))
    for i, (c, n) in enumerate(zip(net.t, net.n)):
        z = n(c(h))
        gb = net.film[i](g)
        h = h + F.gelu(z * (1 + gb[:, :48, None]) + gb[:, 48:, None])
    w = torch.softmax(net.att(h), -1)
    e = net.out(torch.cat([(h * w).sum(-1), h.std(-1)], -1)).reshape(B, 3, 64)
    mf, me = net.map(maps.reshape(B * 3, 3, E.GRID, E.GRID))
    s = net.gru(torch.cat([e, geo, me.reshape(B, 3, 32)], -1))[0][:, -1]
    return s, mf.reshape(B, 3, 16, E.GRID, E.GRID)[:, -1]


def head(net, s, f_last):
    B = s.shape[0]
    z = torch.cat([f_last, net.hproj(s)[..., None, None].expand(B, 16, E.GRID, E.GRID), net.coords.expand(B, 2, E.GRID, E.GRID)], 1)
    return net.heat(z).reshape(B, -1)


def var_split(v, rooms):
    """Total, between-room and within-room variance (summed over dimensions)."""
    tot = float(((v - v.mean(0)) ** 2).sum(1).mean())
    within = float(np.mean(np.concatenate([((v[rooms == r] - v[rooms == r].mean(0)) ** 2).sum(1) for r in np.unique(rooms)])))
    return dict(total=tot, within_room=within, within_fraction=within / (tot + 1e-12))


def grad_norms(net, C, idx, cfg, seed):
    net.train(False)
    gen = torch.Generator().manual_seed(seed)
    x, geo, maps = C.batch(idx, cfg, gen)
    x, maps = x.clone().requires_grad_(True), maps.clone().requires_grad_(True)
    out = net(x, geo, maps)
    loss = E.loss_fn(out, C, idx, "heat")
    net.zero_grad()
    loss.backward()
    groups = dict(csi_encoder=["sub", "t.", "n.", "att", "out", "film", "geo"], map_encoder=["map."], gru=["gru"], head=["hproj", "heat"])
    gn = {}
    for gname, pre in groups.items():
        sq = sum(float((p.grad ** 2).sum()) for n, p in net.named_parameters() if p.grad is not None and any(n.startswith(q) for q in pre))
        gn[gname] = sq ** 0.5
    gn["input_grad_x_std_csi"] = float((x.grad.abs() * x.detach().std()).mean())
    gn["input_grad_x_std_map"] = float((maps.grad.abs() * maps.detach().std()).mean())
    return gn


def main():
    torch.set_num_threads(8)
    D = E.load_data()
    C = CtxCPU(D)
    rooms = np.array([m["room"] for m in D["meta"]])
    res = {}
    for name in ("B_heat_imp", "MAPGEO_heat_imp"):
        cfg = dict(E.EXPS["B" if name == "B_heat_imp" else "MAP"])
        R = []
        for fold in range(4):
            tr, va, te = E.split_indices(D, fold)
            ck = torch.load(CK / f"{name}_fold{fold}_seed0.pt", map_location="cpu", weights_only=False)
            row = dict(fold=fold, val_loss=float(ck["val_loss"]))
            for tag, state in (("init", None), ("best", ck["state"])):
                torch.manual_seed(0)
                net = E.build("heat")
                if state is not None:
                    net.load_state_dict(state)
                net.eval()
                allidx = np.r_[tr, va, te]
                with torch.no_grad():
                    gen = torch.Generator().manual_seed(9_000_000 + 1000 * fold)
                    x, geo, maps = C.batch(allidx, cfg, gen)
                    s, fl = trunk(net, x, geo, maps)
                    hp = net.hproj(s).numpy()
                    lo = head(net, s, fl)
                    rr = rooms[allidx]
                    s_room = torch.stack([s[torch.as_tensor(rr == r)].mean(0) for r in rr])
                    lo_rm = head(net, s_room, fl)
                    p, p_rm = torch.softmax(lo, -1), torch.softmax(lo_rm, -1)
                    # matched swap on test: CSI of another test position of the same room, own context
                    sw = E.donors(D, te, te, "within_room", np.random.default_rng([0, fold, 5]))
                    seed_te = 9_000_000 + 1000 * fold
                    xt, geot, mapst = C.batch(te, cfg, torch.Generator().manual_seed(seed_te))
                    xs = C.batch(te, cfg, torch.Generator().manual_seed(seed_te), sw)[0]
                    s_te, fl_te = trunk(net, xt, geot, mapst)
                    s_sw, _ = trunk(net, xs, geot, mapst)
                    p_te, p_sw = torch.softmax(head(net, s_te, fl_te), -1), torch.softmax(head(net, s_sw, fl_te), -1)
                    XY = C.XY
                    ent = -(p * torch.log(p + 1e-12)).sum(-1).numpy()
                    row[tag] = dict(
                        hproj_variance=var_split(hp, rr),
                        s_variance=var_split(s.numpy(), rr),
                        roommean_s_peak_changes=int((p.argmax(-1) != p_rm.argmax(-1)).sum()),
                        roommean_s_mean_xy_shift_m=float(((p - p_rm) @ XY).norm(dim=-1).mean()),
                        roommean_s_total_variation=float(0.5 * (p - p_rm).abs().sum(-1).mean()),
                        swap_peak_changes=int((p_te.argmax(-1) != p_sw.argmax(-1)).sum()), n_test=int(len(te)),
                        swap_mean_xy_shift_m=float(((p_te - p_sw) @ XY).norm(dim=-1).mean()),
                        swap_total_variation=float(0.5 * (p_te - p_sw).abs().sum(-1).mean()),
                        heat_entropy_nats_median=float(np.median(ent)), uniform_entropy=float(np.log(E.GRID ** 2)))
                row[tag]["grad"] = grad_norms(net, C, tr[:32], cfg, 123 + fold)
            R.append(row)
            print(name, fold, json.dumps({k: row["best"][k] for k in ("roommean_s_peak_changes", "swap_peak_changes", "swap_total_variation")}),
                  "within-room hproj frac", round(row["best"]["hproj_variance"]["within_fraction"], 3), flush=True)
        # saved predictions: train vs test error at the selected checkpoint
        z = np.load(RUNS / f"{name}_seed0.npz", allow_pickle=True)
        T = D["target"]
        err = {}
        for part in ("train", "val", "test"):
            ii = z[f"{part}_idx"].astype(int)
            for dec in ("xy_arg", "xy_exp"):
                e = np.linalg.norm(z[f"{part}/{dec}"] - T[ii], axis=1)
                err[f"{part}_{dec}_median_m"] = float(np.median(e))
        res[name] = dict(folds=R, saved_prediction_errors=err)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "D2_checkpoints.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v["saved_prediction_errors"] for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
