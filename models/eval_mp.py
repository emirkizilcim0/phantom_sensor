"""Final tests on UNSEEN rooms only (6 Dec): the installed system and the new multi-person system on exactly the
same builds (models/multi_frames.py).

Test sets (no model ever trained or was selected on them):
    test_rooms       held-out windows of Areas 1 and 5 (rooms never trained on)
    test_area6       S3DIS Area_6 (a building never trained on)
    test_procedural  Proc_49-56 (floor plans generated on 6 Dec, never trained on)
each in five LiDAR conditions (clear, light fog, medium smoke, dense smoke, stress mix), plus Wi-Fi stress, and
smoke without the scan cleaner (to measure what the cleaner adds).

Systems:
    installed   averaged copies + tracking filter + vote (slam_out/post_filter.json); it has no cleaner, so in
                smoke it reads the raw scans ("_raw" builds); in clear air raw = cleaned
    new         scan cleaner + presence (multi-person) + localization (multi-person) + learned fusion
    presence alone / localization alone: each new network by itself (standalone value)

Metrics per scan after a 3 s warm-up, summed over all scans of a set:
    found / false alarm           someone there and >= 1 reported / nobody there and >= 1 reported
    false alarm, gone >= 4 s      only moments when nobody has been there for at least 4 s
    count exact                   reported number of people = true number (all scans; and with >= 2 people)
    people found / precision      true people matched to a report within 3 m / reports matched
    seen / hidden position error  median distance of matched people (seen by the LiDAR / hidden)
    hidden within 2 m             share of all hidden people with a report within 2 m
    seen / hidden correct         matched people whose visible / hidden call is right
Matching (which report belongs to which person) uses the Hungarian algorithm: in the EVALUATION only.

    python -m models.eval_mp run          -> slam_out/eval_mp.json
    python -m models.eval_mp report       -> slam_out/eval_mp.md
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from models.multi_frames import CACHE, JOINT, MPFrames, names_of, wifi_vectors
from models.multi_person_nets import BURN, FUSION_CK, FusionMP, fusion_features, load_net, match, peaks, run_mission

SETS = ("test_rooms", "test_area6", "test_procedural")
CONDS = ("clear", "fog_light", "smoke_medium", "smoke_dense", "stress")
SETTLE = 22                                  # 4 s of scans
OUT = Path("slam_out/eval_mp.json")


# --------------------------------------------------------------------------- metrics
class Tally:
    def __init__(self):
        self.c = dict(some=0, found=0, none=0, false=0, settled=0, false_settled=0, scans=0, count_ok=0,
                      multi=0, multi_ok=0, people=0, matched=0, reports=0, reports_matched=0, hidden=0, hidden_2m=0,
                      vis_ok=0, seen=0, seen_matched=0, hidden_matched=0)
        self.err_seen, self.err_hidden = [], []

    def add(self, preds, m):
        """preds: per scan an array [N, 3] (x, y, visible 0/1)."""
        gone = 10 ** 6
        for i in range(m.n):
            here = np.flatnonzero(m.status[i] > 0)
            gone = gone + 1 if not len(here) else 0
            if i < BURN:
                continue
            p = preds[i]
            c = self.c
            c["scans"] += 1
            c["count_ok"] += int(len(p) == len(here))
            if len(here) >= 2:
                c["multi"] += 1
                c["multi_ok"] += int(len(p) == len(here))
            if len(here):
                c["some"] += 1
                c["found"] += int(len(p) > 0)
            else:
                c["none"] += 1
                c["false"] += int(len(p) > 0)
                if gone >= SETTLE:
                    c["settled"] += 1
                    c["false_settled"] += int(len(p) > 0)
            truth = m.people[i, here]
            seen = m.status[i, here] == 1
            pairs = match(p[:, :2] if len(p) else np.zeros((0, 2)), truth, 3.0)
            c["people"] += len(here)
            c["matched"] += len(pairs)
            c["reports"] += len(p)
            c["reports_matched"] += len(pairs)
            c["hidden"] += int((~seen).sum())
            c["seen"] += int(seen.sum())
            for a, b, d in pairs:
                (self.err_seen if seen[b] else self.err_hidden).append(d)
                c["seen_matched" if seen[b] else "hidden_matched"] += 1
                c["hidden_2m"] += int((not seen[b]) and d <= 2.0)
                c["vis_ok"] += int(bool(p[a, 2] >= 0.5) == bool(seen[b]))

    def summary(self):
        c = self.c
        r = lambda a, b: round(a / b, 4) if b else None
        med = lambda x: round(float(np.median(x)), 3) if len(x) else None
        return dict(found=r(c["found"], c["some"]), false=r(c["false"], c["none"]),
                    false_settled=r(c["false_settled"], c["settled"]), count_exact=r(c["count_ok"], c["scans"]),
                    count_exact_multi=r(c["multi_ok"], c["multi"]), people_found=r(c["matched"], c["people"]),
                    seen_found=r(c["seen_matched"], c["seen"]), hidden_found=r(c["hidden_matched"], c["hidden"]),
                    precision=r(c["reports_matched"], c["reports"]), seen_err=med(self.err_seen),
                    hidden_err=med(self.err_hidden), hidden_2m=r(c["hidden_2m"], c["hidden"]),
                    vis_correct=r(c["vis_ok"], c["matched"]), scans=c["scans"])


# --------------------------------------------------------------------------- systems
class OldView:
    """An MP build seen as the installed networks expect it (first 10 channels, 12 values)."""

    def __init__(self, m):
        self.m, self.name, self.n, self.grid = m, m.name, m.n, m.grid

    def frames(self, start, stop, prior=None):
        g, v = self.m.frames(start, stop)
        return g[:, :10], v[:, :12]


def installed_predictions(m, device, cfg):
    from models.post_filter import TrackFilter, ensemble, network_outputs
    loc, pres = network_outputs([OldView(m)], cfg["localization"], cfg["presence"], device)
    cells, p_nob, vis, off, p_pres = ensemble(loc, pres, [str(p) for p in cfg["localization"]],
                                              [str(p) for p in cfg["presence"]], 0)
    f = TrackFilter(cfg["lam"], cfg["blur_cells"], cfg["radius_m"], 1.0, want_spread=False)
    occ = np.asarray(m.mm[:, 0]) > 0
    vote = 0.5 * (p_pres + (1 - p_nob))
    out = []
    for t in range(m.n):
        pos, _, _, pvis, _ = f.step(cells[t], vis[t], off[t], occ[t], 0.0, m.grid.origin)
        out.append(np.array([[pos[0], pos[1], float(pvis >= 0.5)]]) if vote[t] >= cfg["threshold"] else np.zeros((0, 3)))
    return out


def new_predictions(m, device, nets, rules):
    pres, loc, fusion, bias = nets
    pl = run_mission(pres, m, device)
    center, off, vis, disp = run_mission(loc, m, device)
    pk = [peaks(center[i], off[i], vis[i], disp[i], m.grid.origin, k=8) for i in range(m.n)]
    x = np.stack([fusion_features(pl[i], pk[i], m.vec[i]) for i in range(m.n)])
    with torch.no_grad():
        fl = fusion(torch.from_numpy(x)[None].to(device))[0][0].cpu()
    fl[:, 0] += bias
    joint = fl.argmax(-1).numpy()
    full, p_alone, l_alone = [], [], []
    for i in range(m.n):
        n = sum(JOINT[int(joint[i])])
        full.append(np.c_[pk[i][:n, :2], pk[i][:n, 3] >= 0.5] if n else np.zeros((0, 3)))
        # presence alone: P(someone) against its validation threshold, then its own count; positions = best peaks
        p = torch.softmax(pl[i].float(), 0)
        na = sum(JOINT[1 + int(p[1:].argmax())]) if float(1 - p[0]) >= rules["pres_threshold"] else 0
        p_alone.append(np.c_[pk[i][:na, :2], pk[i][:na, 3] >= 0.5] if na else np.zeros((0, 3)))
        keep = pk[i][pk[i][:, 2] >= rules["loc_threshold"]]          # localization alone: its own peaks
        l_alone.append(np.c_[keep[:, :2], keep[:, 3] >= 0.5] if len(keep) else np.zeros((0, 3)))
    return dict(new=full, presence_alone=p_alone, localization_alone=l_alone)


INSTALLED_CSI = "slam_out/csi_presence_free.pt"      # the installed system's own Wi-Fi network


def load_build(name, cname, stress=False, csi_ck=None):
    """A test build with Wi-Fi values from ``csi_ck`` (default: the new system's Wi-Fi network)."""
    f = CACHE / f"lidar_{name}_{cname}.npz"
    if not f.is_file():
        return None
    vec, first = wifi_vectors(name, f, csi_ck=csi_ck, devices=0.0, wifi_stress=stress)
    return MPFrames(f, vec, first, name=f"{name}:{cname}{':wifi_stress' if stress else ''}")


def _lowest_threshold(s, y, max_false=0.10):
    """The lowest threshold (= most people found) whose false-alarm rate on nobody-scans is <= max_false."""
    for th in np.round(np.arange(0.05, 0.96, 0.01), 2):
        if np.mean(s[~y] >= th) <= max_false:
            return float(th)
    return 0.96


def operating_points(nets, device):
    """Each network alone gets one operating point from validation (clear + harsh builds), at most 10% false
    alarms: localization = peak score, presence = P(someone) = 1 - P(nobody)."""
    pres, loc, *_ = nets
    ls, ps, ys = [], [], []
    for m in (b for n in names_of("validation") for c in ("clear", "harsh0") if (b := load_build(n, c)) is not None):
        center, off, vis, disp = run_mission(loc, m, device)
        pn = torch.softmax(run_mission(pres, m, device).float(), -1)[:, 0].numpy()
        for i in range(BURN, m.n, 2):
            pk = peaks(center[i], off[i], vis[i], disp[i], m.grid.origin, k=1)
            ls.append(pk[0, 2] if len(pk) else 0.0)
            ps.append(1 - pn[i])
            ys.append(bool((m.status[i] > 0).any()))
    y = np.array(ys)
    return _lowest_threshold(np.array(ls), y), _lowest_threshold(np.array(ps), y)


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    cfg = json.loads(Path("slam_out/post_filter.json").read_text())
    fck = torch.load(getattr(args, "fusion_ck", None) or FUSION_CK, map_location="cpu", weights_only=True)
    fusion = FusionMP(int(fck.get("hidden", 48)))
    fusion.load_state_dict(fck["weights"])
    nets = (load_net("presence", getattr(args, "presence_ck", None)).to(device),
            load_net("localization", getattr(args, "localization_ck", None)).to(device), fusion.to(device).eval(),
            float(fck["nobody_bias"]))
    lth, pth = operating_points(nets, device)
    rules = dict(loc_threshold=lth, pres_threshold=pth, nobody_bias=nets[3])
    print("rules (validation):", rules, flush=True)
    global OUT
    if getattr(args, "out", None):                                     # a second evaluator in parallel
        OUT = Path(args.out)
    res = json.loads(OUT.read_text()) if OUT.is_file() and not args.fresh else {}
    done = set(json.loads(Path(args.skip_from).read_text())["runs"]) if getattr(args, "skip_from", None) else set()
    res["rules"] = rules
    jobs = []
    for st in (args.sets.split(",") if getattr(args, "sets", None) else SETS):
        for n in names_of(st):
            for c in CONDS:
                jobs.append((st, n, c, False, c in ("clear", "fog_light")))
            jobs.append((st, n, "clear", True, True))                   # Wi-Fi stress, clear LiDAR
            for c in ("smoke_medium", "smoke_dense"):
                jobs.append((st, n, f"{c}_raw", False, True))
    for st, n, c, stress, old_too in jobs:
        key = f"{st}|{n}|{c}|{'wifi_stress' if stress else 'wifi_ok'}"
        if key in res.get("runs", {}) or key in done:
            continue
        m = load_build(n, c, stress)
        if m is None:
            continue
        tal = {}
        for sysname, preds in new_predictions(m, device, nets, rules).items():
            tal[sysname] = Tally()
            tal[sysname].add(preds, m)
        if old_too and not getattr(args, "no_installed", False) and (c.endswith("_raw") or c in ("clear", "fog_light")):
            m_old = load_build(n, c, stress, csi_ck=INSTALLED_CSI)        # same LiDAR build, its own Wi-Fi net
            tal["installed"] = Tally()
            tal["installed"].add(installed_predictions(m_old, device, cfg), m_old)
        res.setdefault("runs", {})[key] = dict(set=st, mission=n, cond=c, wifi="stress" if stress else "ok",
                                               people=int(m.K), counts={k: t.c for k, t in tal.items()},
                                               errs={k: (t.err_seen, t.err_hidden) for k, t in tal.items()},
                                               slam_err=float(np.median(m.slam_err)),
                                               slam_err95=float(np.percentile(m.slam_err, 95)),
                                               beams=m.beams.sum(0).tolist())
        tmp = OUT.with_suffix(".tmp")                                  # atomic: never a half-written file
        tmp.write_text(json.dumps(res, default=float) + "\n")
        tmp.replace(OUT)
        print(f"{key}: " + ", ".join(f"{k} {json.dumps({q: v for q, v in t.summary().items() if q in ('found', 'false', 'people_found', 'hidden_err')})}"
                                     for k, t in tal.items()) + f" ({time.time() - t0:.0f} s)", flush=True)
    print("EVAL_MP_DONE", flush=True)


def aggregate(runs, pick):
    tal = {}
    for r in runs:
        if not pick(r):
            continue
        for k, c in r["counts"].items():
            t = tal.setdefault(k, Tally())
            for q, v in c.items():
                t.c[q] = t.c.get(q, 0) + v
            t.err_seen += r["errs"][k][0]
            t.err_hidden += r["errs"][k][1]
    return {k: t.summary() for k, t in tal.items()}


def detector_stats(cond_suffix=""):
    """DR-SPAAM alone per condition (all test builds): candidates above its threshold vs people the LiDAR sees."""
    from models.multi_frames import DETECTOR
    th = float(torch.load(DETECTOR, map_location="cpu", weights_only=True)["threshold"])
    out = {}
    for c in CONDS:
        tp = fp = fn = 0
        for st in SETS:
            for n in names_of(st):
                f = CACHE / f"lidar_{n}_{c}{cond_suffix}.npz"
                if not f.is_file():
                    continue
                with np.load(f) as d:
                    cands, people, status = d["cands"], d["people"], d["status"]
                for i in range(BURN, len(cands)):
                    det = cands[i][cands[i][:, 2] >= th, :2]
                    seen = people[i][status[i] == 1]
                    pairs = match(det, seen, 0.5)
                    tp += len(pairs); fp += len(det) - len(pairs); fn += len(seen) - len(pairs)
        out[c] = dict(recall=round(tp / max(1, tp + fn), 4), precision=round(tp / max(1, tp + fp), 4))
    return out


def report(args):
    res = json.loads(OUT.read_text())
    runs = list(res["runs"].values())
    lines = [f"Rules chosen on validation: {res['rules']}", ""]
    keys = ("found", "false", "false_settled", "count_exact", "count_exact_multi", "people_found", "seen_found",
            "hidden_found", "precision", "seen_err", "hidden_err", "hidden_2m", "vis_correct")
    tables = {}
    groups = [(st, lambda r, st=st: r["set"] == st) for st in SETS] + [
        ("all", lambda r: True), ("single person", lambda r: r["people"] == 1), ("2-4 people", lambda r: r["people"] > 1)]
    for gname, gpick in groups:
        for c in CONDS + ("smoke_medium_raw", "smoke_dense_raw", "clear+wifi_stress"):
            cc, wifi = (c.split("+")[0], "stress") if "+" in c else (c, "ok")
            agg = aggregate(runs, lambda r: gpick(r) and r["cond"] == cc and r["wifi"] == wifi)
            if agg:
                tables[f"{gname}|{c}"] = agg
    for name, agg in tables.items():
        lines += [f"### {name}", "", "| Measure | " + " | ".join(agg) + " |", "|---|" + "---|" * len(agg)]
        for k in keys:
            lines.append(f"| {k} | " + " | ".join("" if agg[s][k] is None else str(agg[s][k]) for s in agg) + " |")
        lines.append("")
    slam = {}
    for r in runs:
        if r["wifi"] == "ok":
            slam.setdefault(r["cond"], []).append(r["slam_err"])
    lines += ["### SLAM error (median per run, m)", ""] + [f"- {c}: {np.median(v):.3f} (runs {len(v)})" for c, v in slam.items()]
    det = detector_stats()
    lines += ["", "### Person detector alone (seen people, 0.5 m)", ""] + [f"- {c}: {json.dumps(v)}" for c, v in det.items()]
    Path("slam_out/eval_mp.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    Path("slam_out/eval_mp_tables.json").write_text(json.dumps(dict(tables=tables, slam={c: float(np.median(v)) for c, v in slam.items()},
                                                                    detector=det, rules=res["rules"]), indent=1) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report", "merge"])
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--sets", help="comma-separated test sets (default: all)")
    ap.add_argument("--out", help="results file (default slam_out/eval_mp.json)")
    ap.add_argument("--skip-from", help="skip the runs already in this results file")
    ap.add_argument("--presence-ck", help="presence network to test (default slam_out/presence_mp.pt)")
    ap.add_argument("--localization-ck", help="localization network to test (default slam_out/localization_mp.pt)")
    ap.add_argument("--fusion-ck", help="fusion network to test (default slam_out/fusion_mp.pt)")
    ap.add_argument("--no-installed", action="store_true", help="do not run the installed system (already scored)")
    a = ap.parse_args()
    if a.cmd == "merge":                                                # merge --out into the main results
        main_res, part = json.loads(OUT.read_text()), json.loads(Path(a.out).read_text())
        main_res.setdefault("runs", {}).update(part.get("runs", {}))
        tmp = OUT.with_suffix(".tmp")
        tmp.write_text(json.dumps(main_res, default=float) + "\n")
        tmp.replace(OUT)
        print("merged", len(part.get("runs", {})), "runs ->", len(main_res["runs"]))
    else:
        run(a) if a.cmd == "run" else report(a)
