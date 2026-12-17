# Compliance ablation and strict candidate — implementation and experiment plan

13 December 2026. **Prepared, not launched.** Nothing installed; the running experiments and their rules are untouched
(no file they import was edited; everything below is new files). Rules: [rules.txt](rules.txt).

## 1. Your points, checked

| # | Point | Finding |
|---|---|---|
| 1 | Installed v4 checkpoints | Confirmed: v4 presence and localization read **11 grid planes** (no `detour_plane`). But they read the 14-value Wi-Fi/scan vector whose **slot 2 is the Wi-Fi detour output** (v4 Wi-Fi: varies 0.32–0.83 on test windows), and the Wi-Fi embedding in slots 3–10 was trained **jointly with the detour loss**. Fusion reads only Wi-Fi streaming and P(person) directly, but inherits through presence/localization outputs. `python -m models.strict_candidate audit <wifi> <presence> <localization>` prints this for any candidate. |
| 2 | Independent ablations | V1 (no detour head), V2 (no `detour_plane`), V3 (both) — `models/strict_candidate.py`. |
| 3 | Inherited detour information | Removed in V3/V4: (a) Wi-Fi from random weights without detour loss, detour output fixed at 0 (weights 0, bias −20; audited: constant 0.0); (b) presence/localization from **random** weights — the default `transfer()` copies `slam_out/wt_s1` single-person nets whose inputs held the detour slot; (c) new Wi-Fi caches (keyed by checkpoint name; 376 old `vec_*` files carry detour); (d) fusion features recomputed; (e) two-window strict not initialised from v5e. No mathematical teacher is used anywhere in V3/V4. |
| 4 | Learned spatial heatmap | V4: Wi-Fi head over 12 bearing sectors × 6 range rings + "nobody", in a frame given by the **known** robot→Tx direction, supervised only by ground-truth coordinates (`heat_label`). Stage 2 (a learned evidence plane in the tracking nets) only if R3 passes. |
| 5 | Two-window sampler | Measured: **0.92 %** of examples from a constant 10 s stop and **0.18 %** overall have ≥ 9 s history; median 4.13 s; **none** has the full 10 s; branch B active in 34 %. Stratified sampler (`models/two_window_strict.py`): ≥ 9 s in **33.8 %** of examples from 10 s stops (6 % overall: 82 % of streams are 7–8 s, where "full" = their whole length, as in evaluation); full 10 s 5.9 %; branch B active 52 %. **The running two-window experiment is sampler-limited**; its result will be reported as such under its original rule. |
| 6 | The "31 %" | Corrected. The v5e spectrum branch does include 0.25 Hz. 31 % is a share of *power*, not of *information*: for simulated hidden still people, AUC 0.698 (v5e's own 4 s spectrum) → 0.721 (10 s, ≥ 0.3 Hz) → 0.725 (10 s incl. 0.1–0.3 Hz). The 0.1–0.3 Hz band adds +0.004 AUC; the longer observation +0.027; all within noise (33 hidden still stops). `slam_out/complex_csi/lowfreq_availability.json` |
| 7 | HALOC time control | Every recording is one forward walk: R² of x on normalised time **0.990–0.998**; walkers never stop (0.07–0.14 m/s). A time memoriser fitted on other recordings gets 0.10–0.73 m. HALOC **cannot** separate position from elapsed time; the pause test (`models/haloc_pause_test.py`) is underpowered by design (≤ 35 s of slow stretches, two folds with none). HALOC is reported as "trajectory phase" only. `slam_out/complex_csi/haloc_confound.json` |
| 8 | Never-seen evaluation | **The existing missions contain no never-seen moments**: in step-2 test missions the LiDAR sees every person within 0–21 scans. Earlier "never seen" numbers meant "not seen for > 30 s". New: `scripts/strict/never_seen_missions.py` (person confined to free space never visible from the route, verified by re-simulating all LiDAR scans) and `models/strict_eval.py` (reports both definitions). |
| 9 | Maths only as diagnostics | Yes; the math-teacher listening policy and the measured detection model stay baselines only. |

**Also found:** `models/presence_hidden_eval.py` (step-2 results) splits "standing / driving" with fusion input 27, which by `fusion_features` is a scan-quality value (share of removed returns); the streaming flag is input 29. Those step-2 standing/driving numbers should be treated as unreliable; `strict_eval.py` uses input 29. The script was not changed.

**Complex CSI (finished today):** complex I/Q adds no measurable spatial information on real data (HALOC: raw I/Q at chance, fusion no better than amplitude; 3DO: nothing — amplitude included — beats guessing the room centre on other days). `slam_out/complex_csi/verdict_localization.txt`

## 2. Experiments, in order (GPU; start only after the current pipeline finishes and you review)

| Step | What | Command | Estimate |
|---|---|---|---|
| 0 | Never-seen missions: **12 dev (Areas 1, 2) + 9 test (Area 6, held out of all training)**. Design: the person stays in a side room (3.5–18 m²) whose doorway is closed in that mission's map (a wall for LiDAR, route planning and the Sionna scene). Geometry-checked 13 Dec: 0 LiDAR hits on the person in all 21 missions (428–1241 route scans each). A first design (a pocket the route never sees) failed: the patrol sees ~all free space. If R5 needs more test missions, add other side rooms of the same Area-6 windows (other seeds). | `python scripts/strict/never_seen_missions.py generate --procs 2` (re-checks every scan after rendering and rejects any mission where the person is hit) | ~30 min |
| 0b | LiDAR builds for them | needs a 3-line registration of the `never_*` set in `models/multi_frames.names_of` (to apply **after** the pipeline, since running jobs import that file) + `python -m models.multi_frames build --set never_test --procs 3` | ~30 min |
| 1 | Strict Wi-Fi (no detour, random init) | `KIROSHI_CSI_LAYOUT=espressif KIROSHI_BAD_WIFI=0.3 python -m models.strict_candidate wifi --variant V3 --out slam_out/strict/wifi_V3.pt` | ~1 h |
| 2 | Heatmap Wi-Fi | same with `--variant V4 --out slam_out/strict/wifi_V4.pt` | ~1.2 h |
| 3 | Tracking nets (presence + localization) | `python -m models.strict_candidate tracking --kind {presence,localization} --variant {V0,V1,V2,V3,V4} --wifi <wifi> --out slam_out/strict/{kind}_{V}.pt` (V0/V2 read v5e; V1/V3 read wifi_V3; V4 wifi_V4) | 10 × ~30 min |
| 4 | Fusion per variant | `python -m models.multi_person_nets train-fusion --select deployed --presence-ck … --localization-ck … --fusion-out slam_out/strict/fusion_{V}.pt --feature-cache D:/kiroshi_cache/strict/fusion_feats_{V}.pkl` (with `KIROSHI_MP_CSI=<variant wifi>`) | 5 × ~20 min |
| 5 | Strict two-window (stratified) | `KIROSHI_CSI_LAYOUT=espressif KIROSHI_BAD_WIFI=0.3 python -m models.two_window_strict train --out slam_out/strict/two_window_strict.pt` | ~1 h |
| 6 | Evaluation | `python -m models.strict_eval --systems slam_out/strict/systems.json --set never_test` and `--set step2_test` | ~30 min |

Full plan ≈ 10–12 h of GPU. **Minimal version (decides R1): steps 0, 0b, 1, 3 for V0 and V3 only, 4, 6 ≈ 4 h.**

## 3. Smallest disproof experiments

* Heatmap (V4): standalone top-cell containment vs an online-map-only network with the same head (R3). Expected to fail on side information (left/right test: 52 % for Wi-Fi alone).
* Strict cost (R1): V3 vs V0 on never-seen missions.
* Two-window: rerun with the stratified sampler (R4).
