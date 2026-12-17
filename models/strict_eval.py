"""Never-seen, wall-occluded people: presence and localization of a whole system (13 Dec 2026). Evaluation only.

A person counts as NEVER SEEN + WALL-OCCLUDED at a scan when the LiDAR has not seen them since the mission started
(status never 1 up to that scan) and the straight line robot -> person crosses at least one WALL cell of the true
map (furniture alone does not count). Truth is used only for scoring.

Per system (Wi-Fi checkpoint + presence + localization + fusion networks), on test missions (clear air + light fog):
  presence   P(the fusion network says someone) on scans where the ONLY people present are never-seen wall-occluded
             people, while the robot is standing with Wi-Fi on (fusion input 29 = streaming flag; note:
             presence_hidden_eval.py used input 27, which is a scan-quality value - see the plan);
             false alarms on scans with nobody present, same condition. At the deployed nobody bias, and at a bias
             that gives 5 % false alarms on these test scans (a matched diagnostic, not a deployable setting).
  location   for the same people: the strongest hidden localization peak (any score) - median / mean / 90th
             percentile error, within 1 m and 2 m; and the share with a REPORTED peak (score >= 0.21) within 2 m.

    python -m models.strict_eval --systems slam_out/strict/systems.json --set step2_test
Each system runs in its own subprocess with KIROSHI_MP_CSI set to its Wi-Fi network (separate Wi-Fi caches).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

LOC_TH = 0.21


def wall_crossed(wall, origin, res, a, b):
    import numpy as np
    d = float(np.linalg.norm(b - a))
    t = np.linspace(0.05, 0.95, max(3, int(d / (res * 0.5))))
    p = a[None] + (b - a)[None] * t[:, None]
    c, r = ((p[:, 0] - origin[0]) / res).astype(int), ((p[:, 1] - origin[1]) / res).astype(int)
    ok = (r >= 0) & (r < wall.shape[0]) & (c >= 0) & (c < wall.shape[1])
    return bool(wall[r[ok], c[ok]].any())


def one(cfg, role, conditions):
    import numpy as np
    import torch

    from models.multi_frames import DATA
    from models.multi_person_nets import BURN, JOINT, FusionMP, fusion_logits, fusion_sequences, load_net, load_set, peaks, run_mission
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    f = torch.load(cfg["fusion"], map_location="cpu", weights_only=True)
    fusion = FusionMP(int(f.get("hidden", 48)))
    fusion.load_state_dict(f["weights"])
    fusion = fusion.to(dev).eval()
    pres, loc = load_net("presence", cfg["presence"]).to(dev), load_net("localization", cfg["localization"]).to(dev)
    missions = load_set(role, conditions=set(conditions), devices=0.35, extra_tags=tuple(conditions))
    if int(os.environ.get("STRICT_EVAL_LIMIT", "0")):
        missions = missions[:int(os.environ["STRICT_EVAL_LIMIT"])]
    seqs = fusion_sequences(missions, pres, loc, dev)
    lgs = fusion_logits(fusion, seqs, dev)
    groups = ("never seen since start", "not seen for > 30 s")          # the second is the older, weaker definition
    acc = {g: dict(only=[], errs=[], rep=[]) for g in groups}
    stand_nobody = []
    for m, lg, (x, y, _n) in zip(missions, lgs, seqs):
        stem = Path(m.file).stem[len("lidar_"):]
        name = next((stem[:-(len(c) + 1)] for c in conditions if stem.endswith("_" + c)), stem)
        z = np.load(DATA / f"{name}.npz")
        wall, origin, res = z["wall"], np.asarray(z["origin"], float), float(z["res"])
        center, off, vis, disp = run_mission(loc, m, dev)
        seen_ever = np.zeros(m.K, bool)
        last = np.full(m.K, -np.inf)
        someone = (lg[:, 1:].max(-1).values - lg[:, 0]).numpy()   # deployed: someone iff this > nobody bias
        for i in range(m.n):
            st = m.status[i]
            seen_ever |= st == 1
            last[st == 1] = m.times[i]
            if i < BURN or x[i, 29] <= 0:                                       # robot standing, Wi-Fi streaming
                continue
            present = np.flatnonzero(st > 0)
            robot = m.robot[i, :2]
            if len(present) == 0:
                stand_nobody.append(someone[i])
                continue
            occl = {k: st[k] == 2 and wall_crossed(wall, origin, res, robot, m.people[i][k]) for k in present}
            sel = {"never seen since start": [k for k in present if occl[k] and not seen_ever[k]],
                   "not seen for > 30 s": [k for k in present if occl[k] and m.times[i] - last[k] > 30]}
            pk = None
            for g, ks in sel.items():
                if len(ks) == len(present):
                    acc[g]["only"].append(someone[i])
                if ks and i % 3 == 0:
                    if pk is None:
                        pk = peaks(center[i], off[i], vis[i], disp[i], m.grid.origin, k=8)
                    hp = pk[pk[:, 3] < 0.5] if len(pk) else pk
                    rep = pk[pk[:, 2] >= LOC_TH, :2] if len(pk) else np.zeros((0, 2))
                    for k in ks:
                        p = m.people[i][k]
                        acc[g]["errs"].append(float(np.linalg.norm(hp[np.argmax(hp[:, 2]), :2] - p)) if len(hp) else np.inf)
                        acc[g]["rep"].append(bool(len(rep) and np.min(np.linalg.norm(rep - p, axis=1)) <= 2.0))
    b = np.array(stand_nobody)
    bias = float(f["nobody_bias"])
    out = dict(scans_nobody_standing=int(len(b)),
               false_alarm_deployed=round(float(np.mean(b - bias > 0)), 4) if len(b) else None)
    for g in groups:
        a, e = np.array(acc[g]["only"]), np.array(acc[g]["errs"])
        fin = e[np.isfinite(e)]
        o = dict(scans_only_these_people=int(len(a)), people_moments=int(len(e)))
        if len(a) and len(b):
            o["presence_recall_deployed"] = round(float(np.mean(a - bias > 0)), 4)
            o["presence_recall_at_5pct_fa_matched"] = round(float(np.mean(a > np.quantile(b, 0.95))), 4)
        if len(e):
            o.update(with_any_hidden_peak=round(float(np.mean(np.isfinite(e))), 4),
                     median_err_m=round(float(np.median(fin)), 3) if len(fin) else None,
                     mean_err_m=round(float(fin.mean()), 3) if len(fin) else None,
                     p90_err_m=round(float(np.percentile(fin, 90)), 3) if len(fin) else None,
                     within_1m=round(float(np.mean(e <= 1)), 4), within_2m=round(float(np.mean(e <= 2)), 4),
                     reported_within_2m=round(float(np.mean(acc[g]["rep"])), 4))
        out[g] = o
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", type=Path)
    ap.add_argument("--set", default="step2_test")
    ap.add_argument("--conditions", default="clear,v_fog_light")
    ap.add_argument("--one")
    args = ap.parse_args()
    if args.one:
        print(json.dumps(one(json.loads(args.one), args.set, args.conditions.split(","))))
        return
    systems = json.loads(args.systems.read_text())
    res = {}
    for name, cfg in systems.items():
        env = dict(os.environ, KIROSHI_MP_CSI=cfg["csi"], KIROSHI_STEP2="1")
        p = subprocess.run([sys.executable, "-m", "models.strict_eval", "--one", json.dumps(cfg), "--set", args.set,
                            "--conditions", args.conditions], env=env, capture_output=True, text=True)
        try:
            res[name] = json.loads(p.stdout.strip().splitlines()[-1])
        except Exception:                                                     # noqa: BLE001
            res[name] = dict(error=p.stderr[-800:])
        print(name, json.dumps(res[name]), flush=True)
    out = Path("slam_out/strict") / f"never_seen_{args.set}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
