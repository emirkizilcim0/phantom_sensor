"""Fixed benchmark: the whole person-sensing chain, old versus new models, on held-out missions.

    python -m models.benchmark

Test missions (never used for training or for choosing checkpoints / thresholds): two held-out S3DIS
windows (Area_1 north, Area_5 centre), 7 missions with different person walks, seeds and Tx positions,
each seen with two LiDAR bodies (a 0.2 m circle and two walking legs) = 14 runs.

For every model version the runtime decision is reproduced exactly:
    v1  (before this upgrade): presence network decides, OR localization P(visible) >= 0.9
    v3: mean of both networks' P(someone) >= threshold (chosen on validation), see models/presence_vote.py
    LoS / NLoS: localization network's P(visible) at its position >= 0.5

Ground truth comes from the simulator: the person's true position every scan, "present" = the person is
in the area, LoS = at least one LiDAR beam hits the person (within 10 m), NLoS = present but no beam hits.

Each number is the mean over the 14 runs with a 95% bootstrap interval (resampling the 7 missions), so
"better" means better beyond the spread between missions. Writes slam_out/benchmark.json and .md.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from models.human_localization_net import LocalizationNet, positions
from models.human_presence_net import PresenceNet, probabilities
from models.presence_vote import MAX_FALSE, VISIBLE_OPTIONS, decide, rates
from models.tracking_common import DATA, TEST, VALIDATION, MissionFrames, build_variant, free_csi_vectors, load

CK = Path("slam_out")
VERSIONS = {
    "v1 (before)": dict(dir=CK / "backup_v1", loc="human_localization_net.pt", legacy=True),
    "v3 (2500 steps)": dict(dir=CK / "backup_v3_2500", loc="human_localization_net.pt"),
    "v3 long (5000 steps)": dict(dir=CK, loc="human_localization_net_long.pt", pres_dir=CK / "backup_v3_2500"),
}
METRICS = [  # (key, label, higher is better)
    ("found", "Person found when present", True),
    ("false", "Person reported when nobody", False),
    ("balanced", "Presence balanced accuracy", True),
    ("los_reported", "Visible (LoS) person reported", True),
    ("status_macro", "Status correct (none/LoS/NLoS, class-balanced)", True),
    ("los_err", "LoS position error, median (m)", False),
    ("nlos_err", "NLoS position error, median (m)", False),
    ("nlos_2m", "NLoS within 2 m", True),
    ("losnlos_acc", "LoS/NLoS accuracy (person present)", True),
    ("hidden_los", "Hidden person called LoS", False),
]


class CsiV1(nn.Module):
    """The reference-free Wi-Fi network as it was before this upgrade (v1)."""

    def __init__(self, sub=52, width=64):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(sub, width, 5, padding=2), nn.ReLU(),
                                  nn.Conv1d(width, width, 5, padding=2, stride=2), nn.ReLU(),
                                  nn.Conv1d(width, width, 5, padding=2, stride=2), nn.ReLU())
        self.emb = nn.Sequential(nn.Linear(3 * width, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 8), nn.Tanh())
        self.out = nn.Linear(8, 1)

    @torch.no_grad()
    def batch(self, windows):
        from models.csi_presence_free import preprocess

        x = torch.from_numpy(np.stack([preprocess(w) for w in windows]))
        h = self.conv(x)
        e = self.emb(torch.cat([h.mean(-1), h.amax(-1), h.std(-1)], -1))
        return torch.sigmoid(self.out(e)[:, 0]).numpy(), e.numpy()


def legacy_load(names):
    cfg = torch.load(CK / "backup_v1/csi_presence_free.pt", map_location="cpu", weights_only=True)
    csi = CsiV1().eval()
    csi.load_state_dict(cfg["weights"])
    out = []
    for n in names:
        for b in ("circle", "legs"):
            version = build_variant(DATA / f"{n}.npz", b)
            out.append(MissionFrames(version, free_csi_vectors(n, b, version, model=csi, tag="_v1")))
    return out


def nets(spec, device):
    vec_dim = 11 if spec.get("legacy") else None
    lc = torch.load(spec["dir"] / spec["loc"], map_location="cpu", weights_only=True)
    loc = LocalizationNet(lc["width"], vec_dim)
    loc.load_state_dict(lc["weights"], strict=not spec.get("legacy"))
    pc = torch.load(spec.get("pres_dir", spec["dir"]) / "human_presence_net.pt", map_location="cpu", weights_only=True)
    pres = PresenceNet(pc["width"], **({"vec_dim": 11} if spec.get("legacy") else {}))
    pres.load_state_dict(pc["weights"])
    return pres.to(device).eval(), loc.to(device).eval(), float(pc["threshold"])


def outputs(missions, pres, loc, device):
    out = []
    for m in missions:
        p_pres = 1 - probabilities(pres, m, device)[:, 0]
        pos, spread, vis, p_loc = positions(loc, m, device)
        out.append(dict(name=m.name, cls=m.cls, err=np.linalg.norm(pos - m.person, axis=1), vis=vis,
                        p_pres=p_pres, p_loc=p_loc))
    return out


def choose_rule(val):
    p = np.concatenate([0.5 * (o["p_pres"] + o["p_loc"]) for o in val])
    vis, cls = np.concatenate([o["vis"] for o in val]), np.concatenate([o["cls"] for o in val])
    best = None
    for visible in VISIBLE_OPTIONS:
        for th in np.round(np.arange(0.05, 0.996, 0.005), 3):
            r = rates(decide(p, vis, th, visible), cls)
            if r["person_reported_when_nobody"] <= MAX_FALSE and (
                    best is None or r["person_found_when_present"] > best[2]["person_found_when_present"]):
                best = (float(th), float(visible), r)
    return dict(threshold=best[0], visible_report=best[1], validation=best[2])


def run_metrics(o, present):
    cls, vis, err = o["cls"], o["vis"], o["err"]
    truth, los, nlos = cls > 0, cls == 1, cls == 2
    say_los = vis >= 0.5
    status = np.where(~present, 0, np.where(say_los, 1, 2))
    mean = lambda m, c: float(np.mean(c[m])) if m.any() else np.nan
    r = dict(found=mean(truth, present), false=mean(~truth, present),
             los_reported=mean(los, present), status_macro=float(np.nanmean([mean(cls == k, status == k) for k in range(3)])),
             los_err=float(np.median(err[los])) if los.any() else np.nan,
             nlos_err=float(np.median(err[nlos])) if nlos.any() else np.nan, nlos_2m=mean(nlos, err <= 2.0),
             losnlos_acc=mean(truth, say_los == los), hidden_los=mean(nlos, say_los))
    r["balanced"] = 0.5 * (r["found"] + 1 - r["false"])
    return r


def summary(runs, missions, rng):
    keys = [k for k, *_ in METRICS]
    arr = np.array([[r[k] for k in keys] for r in runs.values()])
    owner = np.array([missions.index(n.rsplit("_", 1)[0]) for n in runs])
    boot = []
    for _ in range(2000):
        pick = rng.integers(0, len(missions), len(missions))
        rows = np.concatenate([np.flatnonzero(owner == k) for k in pick])
        boot.append(np.nanmean(arr[rows], axis=0))
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    return {k: dict(mean=round(float(np.nanmean(arr[:, i])), 4), ci95=[round(float(lo[i]), 4), round(float(hi[i]), 4)])
            for i, k in enumerate(keys)}


def available(names):
    """Test missions whose recording and both LiDAR versions exist (rendering may still be running)."""
    cache = CK / "feature_cache"
    return [n for n in names if (DATA / f"{n}.npz").is_file()
            and all((cache / f"tracking_{n}_{b}.npz").is_file() for b in ("circle", "legs"))]


def main():
    global TEST
    TEST = available(TEST)
    print("test missions:", TEST, flush=True)
    torch.set_num_threads(8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(0)
    report = dict(test_missions=TEST, runs_per_version=2 * len(TEST), versions={})
    new_test, new_val = None, None
    for name, spec in VERSIONS.items():
        pres, loc, pres_th = nets(spec, device)
        if spec.get("legacy"):
            test = outputs(legacy_load(TEST), pres, loc, device)
            rule = dict(rule="presence network >= its threshold OR P(visible) >= 0.9", threshold=pres_th)
            present = {o["name"]: (o["p_pres"] >= pres_th) | (o["vis"] >= 0.9) for o in test}
        else:
            new_val = new_val or load(VALIDATION)
            new_test = new_test or load(TEST)
            rule = choose_rule(outputs(new_val, pres, loc, device))
            test = outputs(new_test, pres, loc, device)
            present = {o["name"]: decide(0.5 * (o["p_pres"] + o["p_loc"]), o["vis"], rule["threshold"],
                                         rule["visible_report"]) for o in test}
        runs = {o["name"]: run_metrics(o, present[o["name"]]) for o in test}
        report["versions"][name] = dict(rule=rule, summary=summary(runs, TEST, rng),
                                        runs={k: {m: round(v, 4) for m, v in r.items()} for k, r in runs.items()})
        print(name, json.dumps(report["versions"][name]["summary"]), flush=True)
    (CK / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    names = list(VERSIONS)
    lines = [f"Benchmark: {2 * len(TEST)} held-out runs ({len(TEST)} missions x 2 LiDAR bodies); mean [95% interval]", "",
             "| Metric | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for k, label, up in METRICS:
        cells = []
        for n in names:
            s = report["versions"][n]["summary"][k]
            pct = k not in ("los_err", "nlos_err")
            f = (lambda v: f"{100 * v:.0f}%") if pct else (lambda v: f"{v:.2f}")
            cells.append(f"{f(s['mean'])} [{f(s['ci95'][0])}-{f(s['ci95'][1])}]")
        lines.append(f"| {label} ({'higher' if up else 'lower'} is better) | " + " | ".join(cells) + " |")
    (CK / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
