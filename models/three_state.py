"""Three-state occupancy from the Wi-Fi network (Task 4, 13 Dec 2026): OCCUPIED / EMPTY / UNCERTAIN.
Rule: slam_out/three_state/rule.txt. Nothing here is installed.

States per decision (one per stop / per non-overlapping 10 s measured window, as models/csi_two_window.py):
  occupied   P(person) >= t_hi                                    (and, with a reliability head, reliability >= r)
  empty      P(person) <= t_lo                                    (and reliability >= r)
  uncertain  everything else -> listen longer (4 s -> 10 s), or stop elsewhere; the map memory keeps its evidence
The thresholds are fitted on VALIDATION only by a small search that maximises accuracy among confident decisions
subject to: coverage >= 80% (it may not hide its mistakes by calling most things uncertain) and empty-room false
alarms among confident decisions <= 5%. Then scored once on the test sets.

Metrics: occupied recall (people called occupied / all people), empty false-alarm rate (empty windows called
occupied / all empty windows), uncertain rate, coverage, accuracy among confident decisions, expected calibration
error of P(person) (10 bins), and time to the first correct confident detection when an uncertain 4 s answer is
refined at 10 s (4 s or 10 s; never = missed).

    python -m models.three_state --two slam_out/two_window/csi_two_window.pt --baseline <wifi checkpoint>
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np
import torch

MIN_COVERAGE, MAX_FA = 0.80, 0.05


def ece(p, y, bins=10):
    p, y = np.asarray(p), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b) if b < 1 else (p >= a)
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return round(float(tot), 4)


def states(p, rel, t_lo, t_hi, r):
    s = np.full(len(p), 2)                                   # 0 empty, 1 occupied, 2 uncertain
    ok = np.ones(len(p), bool) if rel is None else rel >= r
    s[(p >= t_hi) & ok] = 1
    s[(p <= t_lo) & ok] = 0
    return s


def score(s, y):
    y = np.asarray(y, bool)
    conf = s != 2
    return dict(occupied_recall=round(float(np.mean(s[y] == 1)), 4) if y.any() else None,
                empty_false_alarm=round(float(np.mean(s[~y] == 1)), 4) if (~y).any() else None,
                uncertain_rate=round(float(np.mean(~conf)), 4), coverage=round(float(np.mean(conf)), 4),
                confident_accuracy=round(float(np.mean((s[conf] == 1) == y[conf])), 4) if conf.any() else None,
                confident_false_alarm=round(float(np.mean(s[conf & ~y] == 1)), 4) if (conf & ~y).any() else None)


def fit(p, rel, y):
    """Thresholds on validation: best confident accuracy with coverage >= 80% and confident FA <= 5%."""
    y = np.asarray(y, bool)
    best = None
    grid_t = np.round(np.arange(0.05, 0.96, 0.05), 2)
    grid_r = [0.0] if rel is None else [0.0, 0.5, 0.6, 0.7, 0.8, 0.9]
    for t_lo, t_hi, r in itertools.product(grid_t, grid_t, grid_r):
        if t_lo > t_hi:
            continue
        sc = score(states(p, rel, t_lo, t_hi, r), y)
        if sc["coverage"] < MIN_COVERAGE or (sc["confident_false_alarm"] or 0) > MAX_FA:
            continue
        key = (sc["confident_accuracy"], sc["coverage"])
        if best is None or key > best[0]:
            best = (key, dict(t_lo=float(t_lo), t_hi=float(t_hi), r=float(r)))
    return None if best is None else best[1]


def two_state(p, y, th):
    s = np.where(p >= th, 1, 0)
    return score(s, y)


def time_to_detect(s_early, s_full, y):
    """For people: 4 s if the early answer is a confident 'occupied'; else, if early was uncertain and the 10 s answer
    is 'occupied', 10 s; else never. Share of people detected and mean time over the detected."""
    y = np.asarray(y, bool)
    t = np.where(s_early == 1, 4.0, np.where((s_early == 2) & (s_full == 1), 10.0, np.inf))[y]
    det = np.isfinite(t)
    return dict(detected=round(float(det.mean()), 4), mean_time_s=round(float(t[det].mean()), 2) if det.any() else None,
                share_at_4s=round(float(np.mean(t == 4.0)), 4))


def main():
    from models import csi_presence_free as cf
    from models import csi_two_window as tw
    from models.tracking_common_names import TEST, UNSEEN, VALIDATION
    ap = argparse.ArgumentParser()
    ap.add_argument("--two", type=Path, required=True)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("slam_out/three_state/result.json"))
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = torch.load(args.two, map_location="cpu", weights_only=True)
    os.environ["KIROSHI_CSI_LAYOUT"] = cfg["csi_layout"]
    net = tw.TwoWindowNet(cfg["width"])
    net.load_state_dict(cfg["weights"])
    net.to(dev).eval()
    base = cf.ReferenceFreeCSI(args.baseline)
    names = {"validation": list(VALIDATION), "test": list(TEST) + list(UNSEEN)}
    for f in ("slam_out/multi_missions.json", "slam_out/step2_missions.json"):
        jobs = json.loads(Path(f).read_text())
        names["validation"] += [j["name"] for j in jobs if j["role"] == "validation"]
        names["test"] += [j["name"] for j in jobs if j["role"].startswith("test")]
    if args.limit:
        names = {k: v[:args.limit] for k, v in names.items()}
    data = {}
    for split, nm in names.items():
        st = tw.sim_streams(nm, empty_refs=False)
        pts = tw.decision_points(st)
        y = np.array([p["y"] for p in pts])
        e, f = tw.run_two(net, st, pts, dev, "early"), tw.run_two(net, st, pts, dev, "full")
        be, bf = (tw.run_base(base.net.to(dev).eval(), st, pts, dev, w) for w in ("early", "full"))
        data[split] = dict(y=y, two_early=e, two_full=f, base_early=be, base_full=bf,
                           hidden=np.array([p["hidden"] for p in pts]))
    v, t = data["validation"], data["test"]
    res = dict(rule="slam_out/three_state/rule.txt", min_coverage=MIN_COVERAGE, max_confident_fa=MAX_FA, systems={})
    for name, pe, pf, re_, rf in (
            ("two-window with reliability", "two_early", "two_full", True, True),
            ("two-window, P only", "two_early", "two_full", False, False),
            ("baseline (single window), P only", "base_early", "base_full", None, None)):
        get_p = lambda d, k: d[k]["p"] if isinstance(d[k], dict) else d[k]
        get_r = lambda d, k, use: d[k]["rel"] if use else None
        th = fit(get_p(v, pf), get_r(v, pf, rf), v["y"])
        th_e = fit(get_p(v, pe), get_r(v, pe, re_), v["y"])
        if th is None or th_e is None:
            res["systems"][name] = "no thresholds meet coverage >= 80% and FA <= 5% on validation"
            continue
        s_full = states(get_p(t, pf), get_r(t, pf, rf), **th)
        s_early = states(get_p(t, pe), get_r(t, pe, re_), **th_e)
        # two-state reference at the same 5% FA (validation threshold)
        th2 = float(np.quantile(get_p(v, pf)[~v["y"]], 0.95))
        res["systems"][name] = dict(thresholds_full=th, thresholds_early=th_e,
                                    three_state_full=score(s_full, t["y"]),
                                    three_state_full_hidden_people=score(s_full[t["hidden"] | ~t["y"]], t["y"][t["hidden"] | ~t["y"]]),
                                    two_state_full_same_fa=two_state(get_p(t, pf), t["y"], th2),
                                    calibration_error_full=ece(get_p(t, pf), t["y"]),
                                    time_to_detect=time_to_detect(s_early, s_full, t["y"]))
        print(name, json.dumps(res["systems"][name]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1) + "\n")
    print("saved", args.out)


if __name__ == "__main__":
    main()
