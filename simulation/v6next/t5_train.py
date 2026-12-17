"""Transfer 05 training and VALIDATION-only selection (GPU, metered). Never reads T5 test signals.
    python simulation/v6next/t5_train.py  -> transfer_05/checkpoints/*, transfer_05/selection.json"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation"), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import t5_model as TM  # noqa: E402
from t5_signal import budget  # noqa: E402

SEEDS = (511, 822)
GAINS = (0., .125, .25, .5, 1., 2., 4., 8.)
DEV = "cuda"


def sidew(y):
    left = y[:, 1] > 0
    return np.where(left, .5 / max(left.sum(), 1), .5 / max((~left).sum(), 1))


def first_hit(logits3, hits):
    i = logits3.argmax(-1)
    return np.take_along_axis(hits, i[..., None], -1)[..., 0]


def rate(h, y):
    w = sidew(y); return float((h * w).sum() / w.sum())


def nll(logits3, hits):
    ok = hits.any(-1)
    lp = logits3 - logits3.max(-1, keepdims=True); lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
    return float(-np.log((np.exp(lp) * hits).sum(-1)[ok].clip(1e-9)).mean())


def choose_gain(v, s, k=4):
    grid = [[g, nll(v["prior"][:, k] + g * s[:, k], v["hits"][:, k]), rate(first_hit(v["prior"][:, k] + g * s[:, k], v["hits"][:, k]), v["y"][:, k])] for g in GAINS]
    return dict(chosen=min(grid, key=lambda r: r[1])[0], experimental=min(grid[1:], key=lambda r: r[1])[0], grid=grid)


def fit_trust(d, s_tr, v, s_va, seed=7, steps=3000):
    torch.manual_seed(seed)
    net = TM.Trust().to(DEV)
    x, pr, t, H = (torch.as_tensor(d[k], device=DEV) for k in ("natural", "prior", "t", "hits"))
    st = torch.as_tensor(s_tr, device=DEV)
    vx, vpr, vt, vH = (torch.as_tensor(v[k], device=DEV) for k in ("natural", "prior", "t", "hits"))
    vs = torch.as_tensor(s_va, device=DEV)
    net.mu.copy_(x.mean((0, 1))); net.sd.copy_(x.std((0, 1)).clamp_min(1e-3))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
    best, hist = 1e9, []
    for step in range(1, steps + 1):
        net.train()
        i = torch.randint(len(x), (512,), device=DEV)
        lg, _ = net(x[i], st[i], pr[i], t[i])
        loss = TM.trust_loss(lg, H[i])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % 100 == 0:
            net.eval()
            with torch.no_grad():
                vl = float(TM.trust_loss(net(vx, vs, vpr, vt)[0], vH))
            hist.append([step, float(loss), vl])
            if vl < best:
                best = vl; torch.save(dict(state=net.state_dict(), step=step, val=vl), TM.CK / "trust.pt")
    (TM.CK / "trust.json").write_text(json.dumps(hist))
    net.load_state_dict(torch.load(TM.CK / "trust.pt", weights_only=True)["state"])
    return net.eval()


def main():
    torch.set_num_threads(2)
    g = budget()
    sel = {}
    with g.Budget("T5 training", 600) as clock:
        clock.watchdog()
        t0 = time.time()
        d = TM.load("train", ("natural", "plant"))
        v = TM.load("val", ("natural", "plant", "off"))
        assert not set(d["names"]) & set(v["names"])
        for kind, var, last in (("temporal", "natural", False), ("last", "natural", True), ("temporal", "plant", False)):
            for sd in SEEDS:
                TM.fit(d, v, var, sd, DEV, last=last, clock=clock)
        print("main fits", round(time.time() - t0), flush=True)
        # grouped out-of-fold radio scores on training rooms (4 folds by building) for the trust model
        b = np.unique(d["building"]); rng = np.random.default_rng(3); fold = dict(zip(rng.permutation(b), np.arange(len(b)) % 4))
        f = np.array([fold[x] for x in d["building"]])
        s_oof = np.zeros(d["props"].shape[:3], np.float32)
        for k in range(4):
            tr = np.flatnonzero(f != k)
            TM.fit(d, v, "natural", SEEDS[0], DEV, tag=f"oof{k}", clock=clock, idx=tr)
            te = np.flatnonzero(f == k)
            s_oof[te] = TM.score(TM.load_nets([f"oof{k}"], DEV), d, "natural", DEV, idx=te)
        np.save(TM.RUN / "s_oof_train.npy", s_oof)
        print("oof", round(time.time() - t0), flush=True)
        tags = {k: [f"{k}_{var}_{s}" for s in SEEDS] for k, var in (("temporal", "natural"), ("last", "natural"))}
        tags["plant"] = [f"temporal_plant_{s}" for s in SEEDS]
        sv = {k: TM.score(TM.load_nets(t, DEV), v, "plant" if k == "plant" else "natural", DEV) for k, t in tags.items()}
        sv["off"] = TM.score(TM.load_nets(tags["temporal"], DEV), v, "off", DEV)
        trust = fit_trust(d, s_oof, v, sv["temporal"])
        with torch.no_grad():
            lt, gt = trust(*(torch.as_tensor(a, device=DEV) for a in (v["natural"], sv["temporal"], v["prior"], v["t"])))
        lt, gt = lt.cpu().numpy(), gt.cpu().numpy()
        clock.check(0)
    gains = {k: choose_gain(v, sv[k]) for k in ("temporal", "last", "plant")}
    H, Y = v["hits"], v["y"]
    res = {}
    for k in range(5):
        r = dict(map=rate(first_hit(v["prior"][:, k], H[:, k]), Y[:, k]), coverage=rate(H[:, k].any(-1), Y[:, k]))
        for m in ("temporal", "last", "plant"):
            r[m + "_fixed"] = rate(first_hit(v["prior"][:, k] + gains[m]["experimental"] * sv[m][:, k], H[:, k]), Y[:, k])
            r[m + "_radio_only"] = rate(first_hit(sv[m][:, k], H[:, k]), Y[:, k])
        r["temporal_fixed_off"] = rate(first_hit(v["prior"][:, k] + gains["temporal"]["experimental"] * sv["off"][:, k], H[:, k]), Y[:, k])
        r["trust"] = rate(first_hit(lt[:, k, :3], H[:, k]), Y[:, k])
        r["trust_gain_mean"] = float(gt[:, k].mean())
        res[f"k{k + 1}"] = r
    k5 = res["k5"]
    sel = dict(seeds=SEEDS, tags=tags, gains=gains, validation=res,
               trust_val_loss=json.loads((TM.CK / "trust.json").read_text())[-1],
               positive_control=dict(rule="val k5 planted fixed fusion >= map + 10 points", value=k5["plant_fixed"] - k5["map"],
                                     passed=bool(k5["plant_fixed"] - k5["map"] >= .10)),
               primary=("trust" if k5["trust"] >= k5["temporal_fixed"] else "temporal_fixed"))
    (TM.OUT / "selection.json").write_text(json.dumps(sel, indent=1))
    print(json.dumps({k: {a: round(b, 4) for a, b in r.items()} for k, r in res.items()}, indent=0))
    print("primary", sel["primary"], "plant", sel["positive_control"], "gains", {k: x["experimental"] for k, x in gains.items()})


if __name__ == "__main__":
    main()
