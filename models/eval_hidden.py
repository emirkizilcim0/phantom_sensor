"""Hidden-person placement of localization networks, by how long ago the LiDAR last saw the person (10 Dec 2026).

The question this answers: can the system place a hidden person it has NOT just seen? For every scan with a hidden
person, the nearest report of the network (heatmap peak above the validation threshold) is compared with that
person's true position. Grouped by time since the LiDAR last saw the person, and for "small-room-like" moments
(person within 4 m of both the robot and the transmitter). Validation missions only (clear air + light fog).

    python -m models.eval_hidden slam_out/localization_mp.pt slam_out/mp_ring/localization_mp.pt
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from models.multi_person_nets import load_net, load_set, peaks, run_mission

BINS = ["seen < 2 s ago", "2-10 s ago", "10-30 s ago", "> 30 s or never"]
THRESHOLD = 0.21                                   # localization peak threshold of the installed system


def evaluate(ck, missions, device):
    loc = load_net("localization", ck).to(device)
    res = {b: [] for b in BINS}
    near = {b: [] for b in BINS}
    fp = n_scans = 0
    best = {b: [] for b in BINS}
    ref = {b: [] for b in BINS}
    best_s = {b: [] for b in BINS}
    ref_s = {b: [] for b in BINS}
    b_of = lambda dt: BINS[0] if dt < 2 else BINS[1] if dt < 10 else BINS[2] if dt < 30 else BINS[3]
    for m in missions:
        center, off, vis, disp = run_mission(loc, m, device)
        last = np.full(m.K, -np.inf)
        tx = np.asarray(m.tx[:2], float)
        for i in range(m.n):
            st = m.status[i]
            last[st == 1] = m.times[i]
            last[st == 0] = -np.inf
            if i < 16 or i % 3:
                continue
            pk = peaks(center[i], off[i], vis[i], disp[i], m.grid.origin, k=8)
            rep = pk[pk[:, 2] >= THRESHOLD, :2] if len(pk) else np.zeros((0, 2))
            n_scans += 1
            truth = m.people[i][st > 0]
            if len(rep):                                     # reports more than 1.5 m from anyone present
                far = np.min(np.linalg.norm(rep[:, None] - truth[None], axis=2), axis=1) if len(truth) else np.full(len(rep), np.inf)
                fp += int((far > 1.5).sum())
            r = m.robot[i, :2]
            hp = pk[pk[:, 3] < 0.5] if len(pk) else np.zeros((0, 6))     # best guess: strongest hidden peak, any score
            guess = hp[np.argmax(hp[:, 2]), :2] if len(hp) else None
            free = m.frames(i, i + 1)[0][0, 1] > 0.5                       # mapped-free cells so far: reference guess
            rr, cc = np.nonzero(free)
            centre = m.grid.origin + (np.c_[cc, rr].mean(0) + 0.5) * 0.25 if len(rr) else r
            for k in np.flatnonzero(st == 2):
                bb = b_of(m.times[i] - last[k])
                small = max(np.linalg.norm(m.people[i][k] - r), np.linalg.norm(m.people[i][k] - tx)) <= 4
                if guess is not None:
                    best[bb].append(np.linalg.norm(guess - m.people[i][k]))
                    if small:
                        best_s[bb].append(np.linalg.norm(guess - m.people[i][k]))
                ref[bb].append(np.linalg.norm(centre - m.people[i][k]))
                if small:
                    ref_s[bb].append(np.linalg.norm(centre - m.people[i][k]))
            for k in np.flatnonzero(st == 2):
                dt = m.times[i] - last[k]
                b = BINS[0] if dt < 2 else BINS[1] if dt < 10 else BINS[2] if dt < 30 else BINS[3]
                e = np.min(np.linalg.norm(rep - m.people[i][k], axis=1)) if len(rep) else np.inf
                res[b].append(e)
                if max(np.linalg.norm(m.people[i][k] - r), np.linalg.norm(m.people[i][k] - tx)) <= 4:
                    near[b].append(e)
    out = {}
    for name, d in (("all", res), ("small-room-like", near)):
        n = sum(len(v) for v in d.values())
        allv = np.concatenate([np.asarray(v) for v in d.values() if len(v)])
        out[name] = dict(hidden_moments=n, within_1m=round(float(np.mean(allv <= 1)), 4),
                         within_2m=round(float(np.mean(allv <= 2)), 4),
                         **{b: dict(share=round(len(d[b]) / max(n, 1), 3),
                                    within_1m=round(float(np.mean(np.asarray(d[b]) <= 1)), 4) if d[b] else None)
                            for b in BINS})
    out["wrong reports per scan (> 1.5 m from anyone)"] = round(fp / max(n_scans, 1), 4)
    table = lambda bst, rf: {
        b: dict(network=round(float(np.median(bst[b])), 2) if bst[b] else None,
                within_1m=round(float(np.mean(np.asarray(bst[b]) <= 1)), 3) if bst[b] else None,
                guess_middle_of_seen_area=round(float(np.median(rf[b])), 2) if rf[b] else None,
                cases=len(rf[b])) for b in BINS}
    out["best guess (strongest hidden peak): median error m"] = table(best, ref)
    out["best guess, small-room-like"] = table(best_s, ref_s)
    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ms = load_set("validation", conditions={"clear", "v_fog_light"}, devices=0.35, extra_tags=("v_fog_light",))
    res = {}
    for ck in sys.argv[1:]:
        res[ck] = evaluate(ck, ms, device)
        print(ck, json.dumps(res[ck], indent=1), flush=True)
    out = Path("slam_out/eval_hidden.json")
    old = json.loads(out.read_text()) if out.is_file() else {}
    out.write_text(json.dumps(dict(old, **res), indent=1) + "\n")


if __name__ == "__main__":
    main()
