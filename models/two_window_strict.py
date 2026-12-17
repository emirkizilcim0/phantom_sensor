"""Two-window Wi-Fi network, strict + stratified version (13 Dec 2026). PREPARED ONLY; rules slam_out/strict/rules.txt.

Fixes found in the audit of models/csi_two_window.py (that file is left unchanged while its run is in progress):
* sampler: with sample(), only 0.92 % of the examples from a constant 10 s stop - and 0.18 % of all examples - have
  >= 9 s of history (median 4.13 s, none with the full 10 s; slam_out/two_window/sampler_audit.json), while evaluation
  'full' uses the whole stop. Here: STRATIFIED sampling - 1/3 exactly 4 s (early answer), 1/3 the FULL available
  history at the end of a constant-label stretch (10 s on 10 s stops), 1/3 uniform 4 s .. available.
* strict: random initialisation (no v5e weights, which were trained with the detour loss) and no detour supervision
  (detour labels set to NaN, so the detour loss term never fires); the detour output is fixed at ~0 when saved.

    python -m models.two_window_strict audit-sampler           (CPU: measured history distribution of both samplers)
    KIROSHI_CSI_LAYOUT=espressif KIROSHI_BAD_WIFI=0.3 python -m models.two_window_strict train \
        --out slam_out/strict/two_window_strict.pt               (GPU, NOT launched)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from models import csi_two_window as tw


def run_start(st, s, end):
    pres = st.present[s]
    run = end - 1
    while run > 0 and pres[run - 1] == pres[end - 1] and end - run < tw.WIN_B:
        run -= 1
    return run


def sample_stratified(st, rng, n, p_full=None):
    out = []
    while len(out) < n:
        s = int(rng.integers(len(st)))
        L = len(st.packets[s])
        if L < tw.WIN_A:
            continue
        mode = len(out) % 3
        if mode == 1:                                         # full available history at the end of the stop
            end = L
        else:
            end = int(rng.integers(tw.WIN_A, L + 1))
        avail = end - run_start(st, s, end)
        if avail < tw.WIN_A:
            continue
        hist = tw.WIN_A if mode == 0 else (min(avail, tw.WIN_B) if mode == 1 else int(rng.integers(tw.WIN_A, avail + 1)))
        out.append((s, end, hist))
    return out


def strict_streams(fn):
    def wrapped(*a, **k):
        st = fn(*a, **k)
        st.detour = [np.full_like(d, np.nan) for d in st.detour]    # no geometry-derived supervision
        return st
    return wrapped


def audit_sampler():
    from models.tracking_common_names import TRAIN
    names = list(TRAIN)
    for f in ("slam_out/multi_missions.json", "slam_out/step2_missions.json"):
        names += [j["name"] for j in json.loads(Path(f).read_text()) if j["role"] == "train"]
    st = tw.sim_streams(names[::4])
    res = {}
    for name, fn in (("original", tw.sample), ("stratified", sample_stratified)):
        picks = fn(st, np.random.default_rng(0), 30000)
        h = np.array([p[2] for p in picks]) / 100.0
        L = np.array([len(st.packets[p[0]]) for p in picks])
        res[name] = dict(share_4s=round(float(np.mean(h == 4.0)), 4), share_ge_9s=round(float(np.mean(h >= 9.0)), 4),
                         share_full_10s=round(float(np.mean(h >= 10.0)), 4),
                         share_ge_9s_on_10s_stops=round(float(np.mean(h[L >= 1000] >= 9.0)), 4),
                         median_s=float(np.median(h)), branch_B_on_share=round(float(np.mean(h > 4.5)), 4))
    Path("slam_out/strict").mkdir(parents=True, exist_ok=True)
    Path("slam_out/strict/sampler_compare.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


def train(argv):
    tw.sample = sample_stratified
    tw.sim_streams = strict_streams(tw.sim_streams)
    tw.real_streams = strict_streams(tw.real_streams)
    sys.argv = [sys.argv[0], "train"] + argv                       # no --init: random initialisation
    if "--init" in argv:
        raise SystemExit("strict version: no --init (random initialisation only)")
    import torch
    orig_save = torch.save

    def save(obj, path, *a, **k):                                 # fix the detour output at ~0 in the saved file
        if isinstance(obj, dict) and obj.get("kind") == tw.KIND:
            w = {k2: v.clone() for k2, v in obj["weights"].items()}
            w["heads.weight"][5].zero_()
            w["heads.bias"][5] = -20.0
            obj = dict(obj, weights=w, strict=dict(sampler="stratified", init="random", detour_supervision=False))
        return orig_save(obj, path, *a, **k)
    torch.save = save
    tw.main()


if __name__ == "__main__":
    if sys.argv[1] == "audit-sampler":
        audit_sampler()
    elif sys.argv[1] == "train":
        train(sys.argv[2:])
