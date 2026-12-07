"""Keep-the-best gate for the post-processing (ensemble + tracking filter + smoothed vote), models/post_filter.py.

1. Selection, validation missions only (devices at DEVICE_STOPS of the stops, as in training):
   every combination of
     localization copies  x  presence copies  x  filter (lam, blur)  x  radius  x  vote smoothing
   gets its vote threshold chosen so that the time-with-nobody reported as a person, averaged over the
   validation runs exactly as the benchmark averages it, is at most MAX_FALSE. Score = person found minus
   0.1 x hidden-person median error (m), as models/final_gate.py.
2. One test: the chosen combination vs the installed system (one copy each, no filter, installed rule) on
   the held-out runs (no device / device at every stop) and the unseen building (Area_6).
   Installed (slam_out/post_filter.json, read by slam/person_fusion.py) only if better on the sum of the main
   numbers and no main number worse by more than 2 points (0.10 m for the hidden-person error).
Also reported: hidden person in the right room, and found / false at stricter validation targets.

    python -m models.post_gate          -> slam_out/post_gate.json / .md
    python -m models.post_gate --vs-installed --seeds slam_out/proc_s1 slam_out/proc_s2 slam_out/proc_s3         --soup slam_out/proc_soup --extra-loc "" --extra-pres "" --tag post_gate2
        -> round 2: new seeds (alone, mixed with the installed copies, or as a weight soup) vs the full installed
           system (its copies, filter and rule); slam_out/post_filter.json is replaced only if better, and the
           previous one is kept as slam_out/post_filter_before_<tag>.json.
Also reported: false reports once the person has been gone >= 4 s ("settled"), since most false reports are
the few seconds right after someone leaves.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch

from models.benchmark import CK, METRICS, available, run_metrics, summary
from models.benchmark_unseen import UNSEEN
from models.final_gate import MAIN
from models.post_filter import ensemble, network_outputs, run_filter, same_room, smooth_vote
from models.presence_vote import VISIBLE_OPTIONS
from models.tracking_common import DEVICE_STOPS, TEST, VALIDATION, load

LOC, PRES = "human_localization_net.pt", "human_presence_net.pt"
LOC_SETS, PRES_SETS = {}, {}


def make_sets(seeds, extra_loc, extra_pres, installed=None, soup_dir=None):
    """Copies to try: the installed system's copies ("live" = live model alone, or "installed" = the copies in
    slam_out/post_filter.json), the seeds, the seeds plus extra copies, and optionally the seeds' weight soup."""
    LOC_SETS.clear(), PRES_SETS.clear()
    LOC_SETS["seeds"], PRES_SETS["seeds"] = [d / LOC for d in seeds], [d / PRES for d in seeds]
    if installed:
        LOC_SETS["installed"] = [Path(p) for p in installed["localization"]]
        PRES_SETS["installed"] = [Path(p) for p in installed["presence"]]
        LOC_SETS["seeds+installed"] = LOC_SETS["seeds"] + LOC_SETS["installed"]
        PRES_SETS["seeds+installed"] = PRES_SETS["seeds"] + PRES_SETS["installed"]
    else:
        LOC_SETS["live"], PRES_SETS["live"] = [CK / LOC], [CK / PRES]
    if soup_dir:
        from models.final_gate import soup
        LOC_SETS["soup"] = [soup(LOC_SETS["seeds"], soup_dir / LOC)]
        PRES_SETS["soup"] = [soup(PRES_SETS["seeds"], soup_dir / PRES)]
    if extra_loc:
        LOC_SETS["seeds+extra"] = LOC_SETS["seeds"] + [extra_loc]
    if extra_pres:
        PRES_SETS["seeds+extra"] = PRES_SETS["seeds"] + [extra_pres]


FILTERS = [(0.0, 1.0)] + [(lam, sig) for lam in (0.3, 0.6, 1.0) for sig in (1.0, 2.0, 4.0)]
RADII = (0.0, 0.75, 1.5)
EMAS = (1.0, 0.5, 0.25, 0.1)
MAX_FALSE = 0.10
SCAN_S, SETTLE_S = 0.18, 4.0          # LiDAR scan period; "settled" = person gone for at least 4 s
TH_GRID = np.round(np.arange(0.05, 0.996, 0.005), 3)


def _rate(p, always, mask):
    """Share of ``mask`` frames reported, for every threshold (reported = always or p >= threshold)."""
    if not mask.any():
        return np.full(len(TH_GRID), np.nan)
    a = always[mask]
    rest = np.sort(p[mask][~a])
    return (a.sum() + len(rest) - np.searchsorted(rest, TH_GRID, side="left")) / mask.sum()


def rule_search(runs, max_false=MAX_FALSE):
    """Threshold + visible rule that finds the most people with the run-averaged false reports <= max_false."""
    best = None
    for v in VISIBLE_OPTIONS:
        found = np.nanmean([_rate(r["p"], r["vis"] >= v, r["cls"] > 0) for r in runs], 0)
        false = np.nanmean([_rate(r["p"], r["vis"] >= v, r["cls"] == 0) for r in runs], 0)
        ok = np.flatnonzero(false <= max_false)
        if len(ok):
            i = ok[np.argmax(found[ok])]
            if best is None or found[i] > best["found"]:
                best = dict(threshold=float(TH_GRID[i]), visible_report=float(v), found=float(found[i]), false=float(false[i]))
    return best


def metrics(runs, rule, names, rng):
    per = {}
    for r in runs:
        present = (r["p"] >= rule["threshold"]) | (r["vis"] >= rule["visible_report"])
        m = run_metrics(dict(cls=r["cls"], vis=r["vis"], err=r["err"]), present)
        room = same_room(r["name"], r["pos"], r["person"])
        if room is not None:
            ok_room, has = room
            nl = (r["cls"] == 2) & has
            pr = (r["cls"] > 0) & has
            m["nlos_room"] = float(np.mean(ok_room[nl])) if nl.any() else np.nan
            m["present_room"] = float(np.mean(ok_room[pr])) if pr.any() else np.nan
        else:
            m["nlos_room"] = m["present_room"] = np.nan
        # "settled" false reports: nobody there and the person left >= SETTLE_S ago (or never came)
        since = np.zeros(len(r["cls"]))
        last = -10 ** 9
        for t, c in enumerate(r["cls"]):
            if c > 0:
                last = t
            since[t] = (t - last) * SCAN_S
        settled = (r["cls"] == 0) & (since >= SETTLE_S)
        m["false_settled"] = float(np.mean(present[settled])) if settled.any() else np.nan
        per[r["name"]] = m
    s = summary(per, names, rng)
    for k in ("nlos_room", "present_room", "false_settled"):
        s[k] = dict(mean=round(float(np.nanmean([m[k] for m in per.values()])), 4))
    return s


def build_runs(missions, loc, pres, cfg, cache=None):
    """Runs (per mission) for one configuration; the filter pass is cached per (loc set, lam, blur)."""
    lk, pk, (lam, sig), rad, ema = cfg
    runs = []
    for i, m in enumerate(missions):
        key = (lk, lam, sig, i)
        if cache is None or key not in cache:
            cells, p_nob, vis, off, _ = ensemble(loc, pres, [str(p) for p in LOC_SETS[lk]], [str(PRES_SETS[pk][0])], i)
            pos, pvis = run_filter(m, cells, vis, off, lam, sig, RADII)
            entry = (pos, pvis, p_nob)
            if cache is not None:
                cache[key] = entry
        else:
            entry = cache[key]
        pos, pvis, p_nob = entry
        j = RADII.index(rad)
        p_pres = np.mean([pres[str(p)][i] for p in PRES_SETS[pk]], 0)
        runs.append(dict(name=m.name, cls=m.cls, person=m.person, pos=pos[j], vis=pvis[j],
                         err=np.linalg.norm(pos[j] - m.person, axis=1), p=smooth_vote(p_pres, p_nob, ema)))
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seeds", type=Path, nargs="+", default=[CK / f"retrain_s{i}" for i in (1, 2, 3)])
    ap.add_argument("--extra-loc", type=Path, default=CK / "best_2026-12-04" / LOC, help="'' = none")
    ap.add_argument("--extra-pres", type=Path, default=CK / "scratch_full" / PRES, help="'' = none")
    ap.add_argument("--tag", default="post_gate", help="output name in slam_out/")
    ap.add_argument("--vs-installed", action="store_true",
                    help="baseline = the installed slam_out/post_filter.json system (copies, filter, rule)")
    ap.add_argument("--soup", type=Path, default=None, help="also try the seeds' weight soup, saved in this folder")
    args = ap.parse_args()
    inst = json.loads((CK / "post_filter.json").read_text()) if args.vs_installed else None
    make_sets(args.seeds, args.extra_loc if args.extra_loc and args.extra_loc.is_file() else None,
              args.extra_pres if args.extra_pres and args.extra_pres.is_file() else None, inst, args.soup)
    print("localization sets:", {k: [str(p) for p in v] for k, v in LOC_SETS.items()},
          "\npresence sets:", {k: [str(p) for p in v] for k, v in PRES_SETS.items()}, flush=True)
    torch.set_num_threads(8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(0)
    t0 = time.time()
    loc_all = sorted({str(p) for v in LOC_SETS.values() for p in v})
    pres_all = sorted({str(p) for v in PRES_SETS.values() for p in v})

    # ---------------- 1. selection on validation
    val = load(VALIDATION, devices=DEVICE_STOPS)
    loc, pres = network_outputs(val, loc_all, pres_all, device)
    print(f"validation outputs ready ({time.time() - t0:.0f} s)", flush=True)
    cache, table = {}, []
    base_cfg = (("installed", "installed", (float(inst["lam"]), float(inst["blur_cells"])), float(inst["radius_m"]),
                 float(inst["ema"])) if inst else ("live", "live", (0.0, 1.0), 0.0, 1.0))
    bl = base_cfg[0]
    for cfg in itertools.product(LOC_SETS, PRES_SETS, FILTERS, RADII, EMAS):
        if cfg[2][0] == 0.0 and cfg[2][1] != 1.0:
            continue
        runs = build_runs(val, loc, pres, cfg, cache)
        rule = rule_search(runs)
        if rule is None:
            continue
        s = metrics(runs, rule, VALIDATION, rng)
        score = s["found"]["mean"] - 0.1 * s["nlos_err"]["mean"]
        table.append(dict(cfg=dict(loc=cfg[0], pres=cfg[1], lam=cfg[2][0], blur=cfg[2][1], radius=cfg[3], ema=cfg[4]),
                          rule=rule, score=round(score, 4), found=s["found"]["mean"], false=s["false"]["mean"],
                          nlos_err=s["nlos_err"]["mean"], nlos_room=s["nlos_room"]["mean"], is_base=cfg == base_cfg,
                          key=cfg))
    print(f"{len(table)} combinations scored ({time.time() - t0:.0f} s)", flush=True)
    base = next(r for r in table if r["is_base"])
    best = max(table, key=lambda r: r["score"])
    for r in sorted(table, key=lambda r: -r["score"])[:12] + [base]:
        print(f"  {'BASE ' if r['is_base'] else ''}{r['cfg']}: score {r['score']:.4f} found {r['found']:.3f} "
              f"false {r['false']:.3f} hidden err {r['nlos_err']:.2f} m room {r['nlos_room']:.3f}", flush=True)
    # how much each part adds on validation (best combination with that part switched back)
    parts = {}
    for name, change in (("installed copies" if inst else "no ensemble", lambda c: (bl, bl) + c[2:]), ("no filter", lambda c: c[:2] + ((0.0, 1.0), c[3], c[4])),
                         ("no radius", lambda c: c[:3] + (0.0, c[4])), ("no smoothing", lambda c: c[:4] + (1.0,))):
        k = change(best["key"])
        row = next((r for r in table if r["key"] == k), None)
        if row:
            parts[name] = dict(score=row["score"], found=row["found"], false=row["false"], nlos_err=row["nlos_err"])
    del loc, pres, cache
    report = dict(selection_top=[{k: v for k, v in r.items() if k != "key"} for r in sorted(table, key=lambda r: -r["score"])[:40]],
                  baseline_validation={k: v for k, v in base.items() if k != "key"},
                  chosen_validation={k: v for k, v in best.items() if k != "key"}, ablation_validation=parts)
    print("chosen:", best["cfg"], best["rule"], "| ablation:", json.dumps(parts), flush=True)
    if best is base:      # still measured on test (for the report); the gain is 0, so nothing is installed
        print("validation: the installed system stays best", flush=True)

    # stricter operating points, chosen on validation (reported, not used by the gate)
    val_runs_best = build_runs(val, *network_outputs(val, sorted({str(p) for p in LOC_SETS[best["key"][0]]}),
                                                     sorted({str(p) for p in PRES_SETS[best["key"][1]]}), device), best["key"])
    strict = {f: rule_search(val_runs_best, f) for f in (0.06, 0.08, 0.10)}
    del val, val_runs_best

    # ---------------- 2. one test
    installed = inst or json.loads((CK / "presence_fusion.json").read_text())
    base_rule = dict(threshold=installed["threshold"], visible_report=installed["visible_report"])
    sets = {"held-out, no device": (available(TEST), 0.0), "held-out, device at every stop": (available(TEST), 1.0),
            "unseen building (Area_6)": (available(UNSEEN), 0.0)}
    need_loc = sorted({str(p) for p in LOC_SETS[bl] + LOC_SETS[best["key"][0]]})
    need_pres = sorted({str(p) for p in PRES_SETS[bl] + PRES_SETS[best["key"][1]]})
    res, curve = {}, {}
    for label, (names, dev) in sets.items():
        ms = load(names, devices=dev)
        loc, pres = network_outputs(ms, need_loc, need_pres, device)
        cur = build_runs(ms, loc, pres, base_cfg)
        new = build_runs(ms, loc, pres, best["key"])
        res[label] = dict(current=metrics(cur, base_rule, names, rng), new=metrics(new, best["rule"], names, rng))
        curve[label] = {f"validation false <= {int(100 * f)}%": {k: metrics(new, r, names, rng)[k]["mean"] for k in ("found", "false", "nlos_err")}
                        for f, r in strict.items() if r}
        print(label, json.dumps({w: {k: res[label][w][k]["mean"] for k in ("found", "false", "false_settled", "nlos_err", "nlos_room")}
                                 for w in ("current", "new")}), f"({time.time() - t0:.0f} s)", flush=True)
        del loc, pres, ms
    worse, gain = [], 0.0
    for label, r in res.items():
        for k, sign in MAIN:
            d = sign * (r["new"][k]["mean"] - r["current"][k]["mean"])
            gain += d if k != "nlos_err" else d / 5
            if d < (-0.10 if k == "nlos_err" else -0.02):
                worse.append(f"{label}: {k} {r['current'][k]['mean']:.3f} -> {r['new'][k]['mean']:.3f}")
    install = gain > 0 and not worse
    report.update(test=res, stricter_operating_points=curve, strict_rules=strict, total_gain=round(gain, 4), worse=worse,
                  decision="install post-processing" if install else "keep current system")
    print(json.dumps(dict(total_gain=gain, worse=worse, decision=report["decision"]), indent=1), flush=True)
    if install and not args.dry_run:
        if (CK / "post_filter.json").is_file():                       # keep the previous best system
            (CK / f"post_filter_before_{args.tag}.json").write_text((CK / "post_filter.json").read_text(), encoding="utf-8")
        c = best["cfg"]
        cfg = dict(localization=[str(p) for p in LOC_SETS[c["loc"]]], presence=[str(p) for p in PRES_SETS[c["pres"]]],
                   lam=c["lam"], blur_cells=c["blur"], radius_m=c["radius"], ema=c["ema"],
                   threshold=best["rule"]["threshold"], visible_report=best["rule"]["visible_report"],
                   note="ensemble + tracking filter + smoothed vote, chosen on validation (models/post_gate.py)")
        (CK / "post_filter.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        print("installed slam_out/post_filter.json:", cfg, flush=True)
    rows = ["| Set | Metric | Installed system | With post-processing |", "|---|---|---|---|"]
    extra = [("nlos_room", "Hidden person: right room", True), ("present_room", "Any person: right room", True),
             ("false_settled", "False report, person gone >= 4 s", False)]
    for label, r in res.items():
        for k, txt, _ in METRICS + extra:
            f = (lambda v: f"{v:.2f} m") if k in ("los_err", "nlos_err") else (lambda v: f"{100 * v:.0f}%")
            rows.append(f"| {label} | {txt} | {f(r['current'][k]['mean'])} | {f(r['new'][k]['mean'])} |")
    rows += ["", f"Chosen on validation: {best['cfg']}, rule {best['rule']}",
             f"Decision: **{report['decision']}** (total gain {gain:+.3f}; worse: {worse or 'none'})"]
    (CK / f"{args.tag}.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (CK / f"{args.tag}.json").write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
