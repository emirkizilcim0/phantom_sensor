"""Keep-the-best gate after retraining: new models replace the live ones only if they are better overall.

1. Selection (validation missions only): every combination of presence candidate x localization candidate
   (the current best, each retrained seed, and the "soup" = average weights of the seeds, which all start
   from the current best) gets its vote rule chosen on validation with devices at DEVICE_STOPS of the stops
   (as models/benchmark_devices.py). Validation score = person found under that rule (false reports are
   capped by the rule) minus 0.1 x hidden-person median error in metres. The best combination is chosen.
2. Test, once: chosen vs current best on the held-out test runs (no device and a device at every stop) and on
   the unseen building (Area_6). The new models are installed only if
     - they are better on the sum of the main numbers, and
     - no main number is worse by more than 2 points (0.10 m for the hidden-person error) anywhere.
   Otherwise the live models stay as they are.

    python -m models.final_gate --candidates slam_out/retrain_s1 slam_out/retrain_s2 slam_out/retrain_s3
        -> slam_out/final_gate.json / .md; installs into slam_out/ only when the rule above passes.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from models.benchmark import CK, METRICS, available, choose_rule, run_metrics, summary
from models.benchmark_unseen import UNSEEN
from models.human_localization_net import LocalizationNet, positions
from models.human_presence_net import PresenceNet, probabilities
from models.presence_vote import decide
from models.tracking_common import DEVICE_STOPS, TEST, VALIDATION, load

MAIN = [("found", +1), ("false", -1), ("los_reported", +1), ("status_macro", +1), ("losnlos_acc", +1), ("nlos_err", -1)]
LOC, PRES = "human_localization_net.pt", "human_presence_net.pt"


def soup(paths, out):
    """Average the weights of checkpoints trained from the same start."""
    cks = [torch.load(p, map_location="cpu", weights_only=True) for p in paths]
    w = {}
    for k, v in cks[0]["weights"].items():
        w[k] = (torch.stack([c["weights"][k].float() for c in cks]).mean(0).to(v.dtype)
                if v.is_floating_point() else v)
    ck = dict(cks[0], weights=w, soup_of=[str(p) for p in paths])
    if "threshold" in ck:
        ck["threshold"] = float(np.mean([c["threshold"] for c in cks]))
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, out)
    return out


def net(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = (LocalizationNet(ck["width"]) if path.name == LOC else PresenceNet(ck["width"]))
    m.load_state_dict(ck["weights"])
    return m.to(device).eval()


def run_outputs(missions, pres_paths, loc_paths, device):
    """Each network once per mission; the vote is combined afterwards."""
    pres = {p: [1 - probabilities(net(p, device), m, device)[:, 0] for m in missions] for p in pres_paths}
    loc = {}
    for p in loc_paths:
        n, rows = net(p, device), []
        for m in missions:
            pos, _, vis, p_loc = positions(n, m, device)
            rows.append((np.linalg.norm(pos - m.person, axis=1), vis, p_loc))
        loc[p] = rows
    return pres, loc


def combine(missions, pres_rows, loc_rows):
    return [dict(name=m.name, cls=m.cls, err=e, vis=v, p_pres=pp, p_loc=pl)
            for m, pp, (e, v, pl) in zip(missions, pres_rows, loc_rows)]


def score_set(outs, rule, names, rng):
    runs = {o["name"]: run_metrics(o, decide(0.5 * (o["p_pres"] + o["p_loc"]), o["vis"], rule["threshold"],
                                             rule["visible_report"])) for o in outs}
    return summary(runs, names, rng)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", type=Path, nargs="+", required=True, help="folders with retrained checkpoints")
    ap.add_argument("--baseline", type=Path, default=CK / "best_2026-12-04")
    ap.add_argument("--dry-run", action="store_true", help="never install")
    args = ap.parse_args()
    torch.set_num_threads(8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(0)

    pres_c = [args.baseline / PRES] + [c / PRES for c in args.candidates if (c / PRES).is_file()]
    loc_c = [args.baseline / LOC] + [c / LOC for c in args.candidates if (c / LOC).is_file()]
    for kind, lst in ((PRES, pres_c), (LOC, loc_c)):
        for prefix in ("retrain_s", "proc_s"):                                   # fine-tunes of the same start only
            seeds = [p for p in lst[1:] if p.parent.name.startswith(prefix)]
            if len(seeds) >= 2:
                lst.append(soup(seeds, CK / f"{prefix}oup" / kind))
    print("presence candidates:", [str(p) for p in pres_c], "\nlocalization candidates:", [str(p) for p in loc_c], flush=True)

    # 1. selection on validation only
    val = load(VALIDATION, devices=DEVICE_STOPS)
    vp, vl = run_outputs(val, pres_c, loc_c, device)
    table = []
    for p in pres_c:
        for l in loc_c:
            outs = combine(val, vp[p], vl[l])
            rule = choose_rule(outs)
            s = score_set(outs, rule, VALIDATION, rng)
            score = s["found"]["mean"] - 0.1 * s["nlos_err"]["mean"]
            table.append(dict(presence=str(p), localization=str(l), rule=rule, score=round(score, 4),
                              found=s["found"]["mean"], false=s["false"]["mean"], nlos_err=s["nlos_err"]["mean"]))
            print(f"  {p.parent.name}/{p.stem} + {l.parent.name}/{l.stem}: score {score:.4f} "
                  f"(found {s['found']['mean']:.3f}, false {s['false']['mean']:.3f}, hidden err {s['nlos_err']['mean']:.2f} m)", flush=True)
    base = table[0]
    best = max(table, key=lambda r: r["score"])
    report = dict(selection=table, chosen=best, baseline=base)
    if best is base:
        print("validation: the current best models stay best; nothing to test", flush=True)
        report["decision"] = "keep current models (no candidate better on validation)"
    else:
        # 2. one test: chosen vs baseline
        sets = {"held-out, no device": (available(TEST), 0.0), "held-out, device at every stop": (available(TEST), 1.0),
                "unseen building (Area_6)": (available(UNSEEN), 0.0)}
        res = {}
        for label, (names, dev) in sets.items():
            ms = load(names, devices=dev)
            pp, ll = run_outputs(ms, [Path(base["presence"]), Path(best["presence"])],
                                 [Path(base["localization"]), Path(best["localization"])], device)
            res[label] = {}
            for who, row in (("current", base), ("new", best)):
                outs = combine(ms, pp[Path(row["presence"])], ll[Path(row["localization"])])
                res[label][who] = score_set(outs, row["rule"], names, rng)
        worse, gain = [], 0.0
        for label, r in res.items():
            for k, sign in MAIN:
                d = sign * (r["new"][k]["mean"] - r["current"][k]["mean"])
                gain += d if k != "nlos_err" else d / 5          # 0.1 m of error ~ 2 points
                if d < (-0.10 if k == "nlos_err" else -0.02):
                    worse.append(f"{label}: {k} {r['current'][k]['mean']:.3f} -> {r['new'][k]['mean']:.3f}")
        install = gain > 0 and not worse
        report.update(test=res, total_gain=round(gain, 4), worse=worse,
                      decision="install new models" if install else "keep current models")
        print(json.dumps(dict(total_gain=gain, worse=worse, decision=report["decision"]), indent=1), flush=True)
        if install and not args.dry_run:
            shutil.copy(best["presence"], CK / PRES)
            shutil.copy(best["localization"], CK / LOC)
            rule = dict(threshold=best["rule"]["threshold"], visible_report=best["rule"]["visible_report"],
                        note="vote rule chosen on validation with devices at 35% of stops (models/final_gate.py)")
            (CK / "presence_fusion.json").write_text(json.dumps(rule, indent=2) + "\n", encoding="utf-8")
            print("installed:", best["presence"], best["localization"], rule, flush=True)
        lines = ["| Set | Metric | Current best | New | ", "|---|---|---|---|"]
        for label, r in res.items():
            for k, txt, up in METRICS:
                f = (lambda v: f"{v:.2f} m") if k in ("los_err", "nlos_err") else (lambda v: f"{100 * v:.0f}%")
                lines.append(f"| {label} | {txt} | {f(r['current'][k]['mean'])} | {f(r['new'][k]['mean'])} |")
        lines += ["", f"Decision: **{report['decision']}** (total gain {gain:+.3f}; worse: {worse or 'none'})"]
        (CK / "final_gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (CK / "final_gate.json").write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
