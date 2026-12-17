"""Transfer 05 single test evaluation (CPU). Uses selection.json fixed on validation. Run ONCE.
    python simulation/v6next/t5_eval.py -> transfer_05/scores.json"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "simulation"), str(ROOT / "simulation/robot_testing"), str(ROOT / "simulation/v6next")]
import t5_model as TM  # noqa: E402
from t5_train import sidew, first_hit  # noqa: E402

DEV = "cpu"
NPERM = 20


def wq(v, w, q):
    o = np.argsort(v); c = np.cumsum(w[o]) / w.sum()
    return float(v[o][min(np.searchsorted(c, q), len(v) - 1)])


def metrics(d, k, i):
    y = d["y"][:, k]; p = d["props"][:, k][np.arange(len(i)), i]
    e = np.linalg.norm(p - y, axis=1); w = sidew(y); hit = e < 2
    W = lambda m: float((m * w).sum() / w.sum())
    return dict(hit=W(hit), hit_raw=float(hit.mean()), median=wq(e, w, .5), p90=wq(e, w, .9), within1=W(e < 1), over5=W(e > 5))


def rate_s(h, y, idx):
    w = sidew(y[idx]); return (h[idx] * w).sum() / w.sum()


def boot(hA, hB, y, rooms, n=4000):
    """Paired building bootstrap of side-balanced rate difference A - B."""
    rng = np.random.default_rng(1); ug = np.unique(rooms); ix = {g: np.flatnonzero(rooms == g) for g in ug}
    out = []
    for _ in range(n):
        s = np.concatenate([ix[g] for g in rng.choice(ug, len(ug))])
        out.append(rate_s(hA, y, s) - rate_s(hB, y, s))
    return [float(np.quantile(out, .025)), float(np.quantile(out, .975))]


def perms(d, rng):
    p = np.arange(len(d["room"]))
    for r in np.unique(d["room"]):
        for m in range(4):
            for kd in (0, 1):
                j = np.flatnonzero((d["room"] == r) & (d["mode"] == m) & (d["kind"] == kd))
                p[j] = rng.permutation(j)
    return p


def main():
    torch.set_num_threads(4)
    sel = json.loads((TM.OUT / "selection.json").read_text())
    d = TM.load("test", ("natural", "plant", "off", "swap", "natural68"))
    names = json.loads((TM.OUT / "rooms.json").read_text())
    assert set(d["names"]) == set(names)
    nets = {k: TM.load_nets(t, DEV) for k, t in sel["tags"].items()}
    trust = TM.Trust(); trust.load_state_dict(torch.load(TM.CK / "trust.pt", weights_only=True)["state"]); trust.eval()
    gT, gL, gP = (sel["gains"][k]["experimental"] for k in ("temporal", "last", "plant"))
    primary = sel["primary"]

    def decide(x, s):
        """primary decision logits [N,5,4] (index 3 = none for trust; -inf for fixed)."""
        if primary == "trust":
            with torch.no_grad():
                lg, g = trust(*(torch.as_tensor(a) for a in (x, s, d["prior"], d["t"])))
            return lg.numpy(), g.numpy()
        lg = d["prior"] + gT * s
        return np.concatenate([lg, np.full(lg.shape[:2] + (1,), -np.inf)], -1), np.full(lg.shape[:2], gT)

    S = {"temporal": TM.score(nets["temporal"], d, "natural", DEV)}
    for v in ("off", "swap"):
        S["temporal_" + v] = TM.score(nets["temporal"], d, v, DEV)
    S["last"] = TM.score(nets["last"], d, "natural", DEV)
    S["plant"] = TM.score(nets["plant"], d, "plant", DEV)
    L, G = decide(d["natural"], S["temporal"])
    H, Y = d["hits"], d["y"]
    choice = {"primary": L[..., :3].argmax(-1), "map": d["prior"].argmax(-1),
              "temporal_fixed": (d["prior"] + gT * S["temporal"]).argmax(-1),
              "last_fixed": (d["prior"] + gL * S["last"]).argmax(-1),
              "radio_only": S["temporal"].argmax(-1),
              "off": decide(d["off"], S["temporal_off"])[0][..., :3].argmax(-1),
              "swap": decide(d["swap"], S["temporal_swap"])[0][..., :3].argmax(-1),
              "plant_fixed": (d["prior"] + gP * S["plant"]).argmax(-1)}
    hitof = lambda c: np.take_along_axis(H, c[..., None], -1)[..., 0].astype(float)
    hits = {k: hitof(c) for k, c in choice.items()}
    # matched within-room sequence shuffle and history corruption (current listen kept), averaged over permutations
    rng = np.random.default_rng(11)
    sh, hc = np.zeros(H.shape[:2]), np.zeros(H.shape[:2])
    for _ in range(NPERM):
        p = perms(d, rng)
        xs = d["natural"][p]
        sh += hitof(decide(xs, TM.score(nets["temporal"], d, "natural", DEV, x=xs))[0][..., :3].argmax(-1)) / NPERM
        for k in range(1, 5):
            xc = xs.copy(); xc[:, k] = d["natural"][:, k]
            ck = decide(xc, TM.score(nets["temporal"], d, "natural", DEV, x=xc))[0][..., :3].argmax(-1)
            hc[:, k] += hitof(ck)[:, k] / NPERM
    hc[:, 0] = hits["primary"][:, 0]
    hits["shuffled"], hits["history_corrupt"] = sh, hc
    # T4 magnitude ranker (assumes one fixed site; complex half zeroed) at k=5, and T4 combined (complex features; reference)
    import t4_rank as R4
    base4 = R4.OUT
    out4 = {}
    Tt = lambda a: torch.as_tensor(a, dtype=torch.float32)
    for name, sub, x in (("t4_magnitude", "magnitude", np.concatenate([np.zeros_like(d["natural"]), d["natural"]], -1)),
                         ("t4_combined_complex", None, d["natural68"])):
        R4.OUT = base4 / sub if sub else base4
        n4 = R4.load("natural")
        gain = json.loads((base4 / sub / "validation.json").read_text())["experimental"] if sub else json.loads((base4 / "rank_selection.json").read_text())["natural"]["experimental"]
        z = torch.cat([R4.votes(n4, Tt(x[i:i + 512]), Tt(d["st"][i:i + 512]), Tt(d["tx"][i:i + 512]), Tt(d["props"][i:i + 512, 4])) for i in range(0, len(x), 512)]).numpy()
        c = np.zeros_like(choice["map"]); c[:, 4] = (d["prior"][:, 4] + gain * z).argmax(-1)
        out4[name] = hitof(c)[:, 4]
    R4.OUT = base4
    rooms = d["building"]
    res = dict(primary_model=primary, n=int(len(Y)), buildings=int(len(np.unique(rooms))), per_prefix={})
    for k in range(5):
        r = {m: metrics(d, k, c[:, k]) for m, c in choice.items()}
        y = Y[:, k]
        r["shuffled"] = dict(hit=float(rate_s(hits["shuffled"][:, k], Y[:, k], np.arange(len(y)))))
        r["history_corrupt"] = dict(hit=float(rate_s(hits["history_corrupt"][:, k], Y[:, k], np.arange(len(y)))))
        r["coverage3"] = float(rate_s(H[:, k].any(-1).astype(float), y, np.arange(len(y))))
        res["per_prefix"][f"k{k + 1}"] = r
    k = 4; y = Y[:, k]; hp = hits["primary"][:, k]
    res["t4_k5"] = {n: float(rate_s(h, y, np.arange(len(y)))) for n, h in out4.items()}
    cmp = {}
    for ctl in ("map", "shuffled", "history_corrupt", "last_fixed", "temporal_fixed", "off", "swap"):
        hb = hits[ctl][:, k]
        cmp[ctl] = dict(diff=float(rate_s(hp, y, np.arange(len(y))) - rate_s(hb, y, np.arange(len(y)))), ci=boot(hp, hb, y, rooms))
    for n, h in out4.items():
        cmp[n] = dict(diff=float(rate_s(hp, y, np.arange(len(y))) - rate_s(h, y, np.arange(len(y)))), ci=boot(hp, h, y, rooms))
    cmp["plant_vs_map"] = dict(diff=float(rate_s(hits["plant_fixed"][:, k], y, np.arange(len(y))) - rate_s(hits["map"][:, k], y, np.arange(len(y)))),
                               ci=boot(hits["plant_fixed"][:, k], hits["map"][:, k], y, rooms))
    res["comparisons_k5"] = cmp
    res["pass"] = dict(over_map=cmp["map"]["diff"] >= .03 and cmp["map"]["ci"][0] > 0,
                       over_shuffled=cmp["shuffled"]["diff"] >= .03 and cmp["shuffled"]["ci"][0] > 0)
    res["pass"]["passed"] = bool(res["pass"]["over_map"] and res["pass"]["over_shuffled"])
    hm = hits["map"][:, k]
    res["rescues_reversals_k5"] = dict(rescues=int(((hp == 1) & (hm == 0)).sum()), reversals=int(((hp == 0) & (hm == 1)).sum()),
                                       changed=int((choice["primary"][:, k] != choice["map"][:, k]).sum()))
    pr = np.exp(L[:, k] - L[:, k].max(-1, keepdims=True)); pr /= pr.sum(-1, keepdims=True)
    pf = pr[np.arange(len(pr)), choice["primary"][:, k]]
    bins = np.clip((pf * 10).astype(int), 0, 9)
    res["calibration_k5"] = dict(brier=float(((pf - hp) ** 2).mean()), mean_pred=float(pf.mean()), mean_hit=float(hp.mean()),
                                 ece=float(sum(abs(pf[bins == b].mean() - hp[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())),
                                 none_prob_mean=float(pr[:, 3].mean()), none_when_uncovered=float(pr[~H[:, k].any(-1), 3].mean()),
                                 none_when_covered=float(pr[H[:, k].any(-1), 3].mean()), trust_gain_mean=float(G[:, k].mean()))
    moved = d["q"][:, 4] != d["q"][:, 3]
    br = {}
    for name, m in (("stationary", d["kind"] == 0), ("walking", d["kind"] == 1), ("moved_before_last_listen", moved),
                    *[(f"motion_{t}", d["mode"] == i) for i, t in enumerate(("breathing", "sway", "lean", "still"))]):
        ii = np.flatnonzero(m)
        br[name] = dict(n=int(len(ii)), **{c: float(rate_s(hits[c][:, k], y, ii)) for c in ("primary", "map", "shuffled", "history_corrupt", "last_fixed", "temporal_fixed", "plant_fixed")})
        br[name]["primary_minus_map_ci"] = boot(hits["primary"][ii, k], hits["map"][ii, k], y[ii], rooms[ii])
    res["breakdown_k5"] = br
    res["centre_audit"] = audit(d)
    (TM.OUT / "scores.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(TM.OUT / "test_decisions.npz", **{f"choice_{k}": c for k, c in choice.items()}, primary_logits=L, trust_gain=G,
                        **{f"score_{k}": s for k, s in S.items()}, shuffled_hit=sh, history_corrupt_hit=hc)
    print(json.dumps({k: res["per_prefix"]["k5"][k]["hit"] for k in res["per_prefix"]["k5"] if isinstance(res["per_prefix"]["k5"][k], dict)}, indent=0))
    print(json.dumps(res["comparisons_k5"], indent=0)); print(res["pass"], res["t4_k5"])


def audit(d):
    """Floor, 32 cm clearance and hidden-at-every-scan for every proposal centre (simulator geometry; audit only)."""
    import gpua_plan as gp
    from t4_floor import truth
    import t5_missions as MS
    src = MS.sources(); rooms = json.loads((TM.OUT / "rooms.json").read_text())
    P = dict(np.load(TM.RUN / "props_test.npz"))
    out = {f"k{k + 1}": dict(floor=[], clear=[], clear_hidden=[]) for k in range(5)}
    for i, n in enumerate(P["names"]):
        adir, window, area, sw, u, route = src[n]
        gp.sim.AREA_DIR = Path(adir)
        win = gp.sim.load_window(area, window); free = gp.free_grid(win)
        xy, _ = gp.timeline([np.asarray(sw[s]) for s in route["stops"]], 10., np.asarray(u), win, free)
        scans = np.unique(xy[np.arange(0, len(xy), 100 / 5.5).astype(int)], axis=0)
        fr = rooms[n]["frame"]
        for k in range(5):
            p = P["props"][i, k] + TM.SHIFT
            fl, cl = truth(win, fr, p)
            wp = p @ np.stack([fr["u"], fr["v"]]) + np.asarray(fr["origin"])
            seen = gp.visible(win, scans, wp, .32)
            out[f"k{k + 1}"]["floor"] += fl.tolist(); out[f"k{k + 1}"]["clear"] += cl.tolist(); out[f"k{k + 1}"]["clear_hidden"] += (cl & ~seen).tolist()
    return {k: {a: float(np.mean(b)) for a, b in v.items()} | {"n": len(v["floor"])} for k, v in out.items()}


if __name__ == "__main__":
    main()
