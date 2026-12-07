"""Diagnostics on the 14 held-out benchmark runs (final models, no devices):

1. Error breakdown: where presence misses, false reports and position errors come from
   (driving vs Wi-Fi sensing, visible vs hidden, near vs far from the Wi-Fi line, time since last seen).
2. Sensor ablation: the same trained models with one input switched off at test time
   (no Wi-Fi input; no LiDAR person detector), to measure how much the system relies on each.
3. Heatmap coverage: for hidden people, is the true position inside the area holding 50% / 80% of the
   localization heatmap, and how big is that area?

    python -m models.diagnose        -> slam_out/diagnose.json
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch

from models.benchmark import CK, available, nets
from models.human_localization_net import positions
from models.human_presence_net import probabilities
from models.presence_vote import decide
from models.tracking_common import CELL, TEST, idle_vector, load, run_sequence

NEAR_LINK = 1.5
FPS = 5.5


def run(missions, pres, loc, rule, device, heat=False):
    out = []
    for m in missions:
        p_pres = 1 - probabilities(pres, m, device)[:, 0]
        pos, spread, vis, p_loc = positions(loc, m, device)
        say = decide(0.5 * (p_pres + p_loc), vis, rule["threshold"], rule["visible_report"])
        r = dict(name=m.name, cls=m.cls, say=say, vis=vis, err=np.linalg.norm(pos - m.person, axis=1),
                 streaming=m.vec[:, 0] > 0, robot=m.robot[:, :2], person=m.person, tx=np.asarray(m.tx)[:2])
        if heat:
            h = run_sequence(loc, m, device)[0].float()
            p = h.flatten(1).softmax(1).numpy()
            r_, c_, ok = m.grid.index(m.person)
            idx = np.clip(r_, 0, m.grid.shape[0] - 1) * m.grid.shape[1] + np.clip(c_, 0, m.grid.shape[1] - 1)
            order = np.argsort(-p, axis=1)
            rank = np.argmax(order == idx[:, None], axis=1)               # position of the true cell in the ranking
            cum = np.cumsum(np.take_along_axis(p, order, 1), axis=1)
            r.update(n50=np.argmax(cum >= 0.5, axis=1) + 1, n80=np.argmax(cum >= 0.8, axis=1) + 1, rank=rank, inside=ok)
        out.append(r)
    return out


def since(mask):
    """Seconds since ``mask`` was last true at each step (inf if never)."""
    out, last = np.full(len(mask), np.inf), None
    for i, v in enumerate(mask):
        if v:
            last = i
        if last is not None:
            out[i] = (i - last) / FPS
    return out


def breakdown(runs):
    rows = {}

    def add(key, found_mask, cond):
        a = rows.setdefault(key, [0, 0])
        a[0] += int(cond[found_mask].sum())
        a[1] += int(found_mask.sum())

    total_miss = total_false = 0
    miss, false = {}, {}
    hid_err = {}
    for r in runs:
        cls, say, s = r["cls"], r["say"], r["streaming"]
        present, los, hid = cls > 0, cls == 1, cls == 2
        detour = (np.linalg.norm(r["person"] - r["tx"], axis=1) + np.linalg.norm(r["person"] - r["robot"], axis=1)
                  - np.linalg.norm(r["robot"] - r["tx"], axis=1))
        near = s & (detour <= NEAR_LINK)
        t_seen = since(los)
        t_gone = since(present)
        cats_p = {"visible (LiDAR sees them)": los,
                  "hidden, robot driving (Wi-Fi off)": hid & ~s,
                  "hidden, sensing, near Wi-Fi line (<=1.5 m detour)": hid & near,
                  "hidden, sensing, far from Wi-Fi line": hid & s & ~near}
        for k, m in cats_p.items():
            add("found | " + k, m, say)
            miss[k] = miss.get(k, 0) + int((m & ~say).sum())
            if k.startswith("hidden"):
                e = hid_err.setdefault(k, [])
                e += list(r["err"][m & say])
        for k, m in {"hidden, seen < 3 s ago": hid & (t_seen < 3), "hidden, seen 3-15 s ago": hid & (t_seen >= 3) & (t_seen < 15),
                     "hidden, seen > 15 s ago or never": hid & (t_seen >= 15)}.items():
            add("found | " + k, m, say)
        absent = ~present
        cats_a = {"nobody, person left < 5 s ago": absent & (t_gone < 5),
                  "nobody, person left 5-20 s ago": absent & (t_gone >= 5) & (t_gone < 20),
                  "nobody, longer or never there": absent & (t_gone >= 20),
                  "nobody, robot driving": absent & ~s, "nobody, Wi-Fi sensing": absent & s}
        for k, m in cats_a.items():
            add("reported | " + k, m, say)
        for k in ("nobody, person left < 5 s ago", "nobody, person left 5-20 s ago", "nobody, longer or never there"):
            false[k] = false.get(k, 0) + int((cats_a[k] & say).sum())
        total_miss += int((present & ~say).sum())
        total_false += int((absent & say).sum())
    rate = {k: dict(rate=round(a[0] / max(1, a[1]), 3), scans=a[1]) for k, a in rows.items()}
    return dict(rates=rate,
                share_of_misses={k: round(v / max(1, total_miss), 3) for k, v in miss.items()},
                share_of_false_reports={k: round(v / max(1, total_false), 3) for k, v in false.items()},
                hidden_error_median_m={k: round(float(np.median(v)), 2) if v else None for k, v in hid_err.items()})


def summary(runs):
    cls = np.concatenate([r["cls"] for r in runs])
    say = np.concatenate([r["say"] for r in runs])
    vis = np.concatenate([r["vis"] for r in runs])
    err = np.concatenate([r["err"] for r in runs])
    present = cls > 0
    hid = cls == 2
    status = np.where(~say, 0, np.where(vis >= 0.5, 1, 2))
    return dict(found=round(float(say[present].mean()), 3), false=round(float(say[~present].mean()), 3),
                status_macro=round(float(np.mean([np.mean(status[cls == k] == k) for k in range(3)])), 3),
                hidden_error_median_m=round(float(np.median(err[hid])), 2),
                hidden_called_visible=round(float(np.mean(vis[hid] >= 0.5)), 3))


def main():
    torch.set_num_threads(8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = available(TEST)
    pres, loc, _ = nets(dict(dir=CK, loc="human_localization_net.pt"), device)
    rule = json.loads((CK / "presence_fusion.json").read_text(encoding="utf-8"))
    missions = load(names)
    report = {}
    full = run(missions, pres, loc, rule, device, heat=True)
    report["breakdown"] = breakdown(full)
    # heatmap coverage for hidden people
    cov = {}
    hid = np.concatenate([r["cls"] == 2 for r in full])
    rank = np.concatenate([r["rank"] for r in full])[hid]
    for q in ("n50", "n80"):
        n = np.concatenate([r[q] for r in full])[hid]
        cov[q] = dict(true_position_inside=round(float(np.mean(rank < n)), 3),
                      median_area_m2=round(float(np.median(n) * CELL * CELL), 1))
    report["heatmap_coverage_hidden"] = cov
    # ablation by switching an input off at test time
    abl = {"both sensors (normal)": summary(full)}
    no_wifi = []
    for m in missions:
        c = copy.copy(m)
        c.vec = np.stack([idle_vector(v) for v in m.vec[:, -1]])
        no_wifi.append(c)
    abl["no Wi-Fi input"] = summary(run(no_wifi, pres, loc, rule, device))
    no_det = []
    for m in missions:
        c = copy.copy(m)
        c.dynamic = m.dynamic.copy()
        c.dynamic[:, 2:5] = 0                      # detector score, dx, dy channels
        no_det.append(c)
    abl["no LiDAR person detector"] = summary(run(no_det, pres, loc, rule, device))
    report["ablation_input_off"] = abl
    (CK / "diagnose.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
