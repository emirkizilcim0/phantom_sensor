"""CPU preflight for the 2-D learnability control (protocol section 5). Training-side backgrounds only.
    python simulation/v6next/learn2d_preflight.py -> slam_out/v6_next/learnability_2d/preflight.json"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import torch  # noqa: E402
import learn2d as T  # noqa: E402

torch.set_num_threads(8)


def proc(h, xy, ph, kind, snr, seed, stage="am1"):
    g = torch.Generator().manual_seed(seed)
    return T.process(h, xy, ph, kind, snr, g, stage).double()


def main():
    bg = np.load(T.CACHE / "bg_train.npz")
    H = torch.as_tensor(bg["h"])
    rng = np.random.default_rng(11)
    res = {}
    n = 24
    idx = rng.choice(len(H), n, replace=False)
    h = H[idx]
    ph = torch.as_tensor(rng.uniform(0, 2 * np.pi, (n, 3)))
    snr = torch.as_tensor(rng.uniform(15, 30, n))
    # ---- (4) label change with injection off: identical inputs
    a = proc(h, torch.zeros(n, 2, dtype=torch.float64), ph, "none", snr, 5)
    b = proc(h, torch.as_tensor(rng.uniform(-5, 5, (n, 2))), ph, "none", snr, 5)
    res["injection_off_label_invariance_max_abs"] = float((a - b).abs().max())
    # ---- (1)/(2) responses per stage, matched nuisance; rank of the 2-axis response
    stages = ["clean_cue", "esp32", "avg", "am1"]
    base_xy = torch.as_tensor(rng.uniform(-3, 3, (n, 2)))
    for kind in ("new", "new_noref", "old"):
        for stage in stages:
            p0 = proc(h, base_xy, ph, kind, snr, 7, stage)
            out = {}
            for dlt in (0.5, 2.0):
                px = proc(h, base_xy + torch.tensor([dlt, 0.0]), ph, kind, snr, 7, stage)
                py = proc(h, base_xy + torch.tensor([0.0, dlt]), ph, kind, snr, 7, stage)
                nuis = proc(h, base_xy, ph, kind, snr, 8, stage)                       # same labels, new impairment draw
                Jx = (px - p0).reshape(n, -1); Jy = (py - p0).reshape(n, -1)
                sv = [np.linalg.svd(torch.stack([Jx[i], Jy[i]], 1).numpy(), compute_uv=False) for i in range(n)]
                out[f"d{dlt}"] = dict(resp_x=float(Jx.norm(dim=1).median()), resp_y=float(Jy.norm(dim=1).median()),
                                      nuisance=float((nuis - p0).reshape(n, -1).norm(dim=1).median()) if stage != "clean_cue" else 0.0,
                                      sv_ratio_min_over_max_median=float(np.median([s[1] / (s[0] + 1e-30) for s in sv])))
            # same x - y, different x + y
            q1 = proc(h, base_xy, ph, kind, snr, 7, stage)
            q2 = proc(h, base_xy + torch.tensor([1.5, 1.5]), ph, kind, snr, 7, stage)
            out["same_difference_pair_distance"] = float((q2 - q1).reshape(n, -1).norm(dim=1).median())
            out["nan"] = bool(torch.isnan(p0).any()); out["clipped_fraction"] = float((p0.abs() >= 29.999).float().mean()) if stage == "am1" else 0.0
            out["constant_rows"] = int((p0.reshape(n, p0.shape[1], -1).std(1) < 1e-9).any(-1).sum()) if stage in ("avg", "am1") else 0
            res[f"{kind}|{stage}"] = out
    # ---- (3) learned linear probe (ridge) on generic covariance features, held-out training-side draws
    def feats(x):
        x = x - x.mean(1, keepdim=True)
        c = torch.einsum("btk,btl->bkl", x, x) / x.shape[1]
        c = c / c.diagonal(dim1=1, dim2=2).mean(1)[:, None, None]
        iu = torch.triu_indices(52, 52)
        return c[:, iu[0], iu[1]].numpy()
    m = 900
    sel = rng.choice(len(H), m, replace=True)
    xy = torch.as_tensor(rng.uniform(-5, 5, (m, 2))); ph2 = torch.as_tensor(rng.uniform(0, 2 * np.pi, (m, 3)))
    snr2 = torch.as_tensor(rng.uniform(15, 30, m))
    probe = {}
    for kind in ("new", "new_noref", "old", "none"):
        F = np.concatenate([feats(proc(H[sel[i:i + 100]], xy[i:i + 100], ph2[i:i + 100], kind, snr2[i:i + 100], 100 + i)) for i in range(0, m, 100)])
        tr, te = np.arange(600), np.arange(600, m)
        for lab_name, Y in (("true", xy.numpy()), ("shuffled", xy.numpy()[rng.permutation(m)])):
            r = {}
            for ax in (0, 1):
                mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-9
                Xt, Xe = (F[tr] - mu) / sd, (F[te] - mu) / sd
                w = np.linalg.solve(Xt.T @ Xt + 300.0 * np.eye(Xt.shape[1]), Xt.T @ (Y[tr, ax] - Y[tr, ax].mean()))
                pr = Xe @ w + Y[tr, ax].mean()
                r["xy"[ax]] = dict(r2=float(1 - ((pr - Y[te, ax]) ** 2).mean() / Y[te, ax].var()), mae=float(np.median(np.abs(pr - Y[te, ax]))))
            probe[f"{kind}|{lab_name}"] = r
    res["ridge_probe_covariance_features"] = probe
    # ---- (5) tiny fixed-batch fit + gradients, both models
    tiny = {}
    hb = H[:32]; xyb = torch.as_tensor(rng.uniform(-5, 5, (32, 2))); phb = torch.as_tensor(rng.uniform(0, 6.28, (32, 3)))
    xb = proc(hb, xyb, phb, "new", torch.full((32,), 22.0, dtype=torch.float64), 3).float()
    for name in ("simple", "v6enc"):
        torch.manual_seed(0)
        net = T.build(name)
        opt = torch.optim.Adam(net.parameters(), lr=2e-3)
        l0 = None
        for it in range(300):
            loss = torch.nn.functional.smooth_l1_loss(net(xb) / 5.0, xyb.float() / 5.0)
            opt.zero_grad(); loss.backward()
            if it == 0:
                l0 = float(loss)
                enc = [p for n_, p in net.named_parameters() if n_.startswith(("c.", "e."))]
                g = sum(float((p.grad ** 2).sum()) for p in enc if p.grad is not None) ** 0.5
                finite = all(torch.isfinite(p.grad).all() for p in enc if p.grad is not None)
            opt.step()
        tiny[name] = dict(loss_first=l0, loss_after_300=float(loss), encoder_grad_norm_first=g, grads_finite=bool(finite))
    res["tiny_batch_fit"] = tiny
    (T.OUT / "preflight.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:6000])


if __name__ == "__main__":
    main()
