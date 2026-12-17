# Observability sweep and evaluation corrections — interim (13 Dec 2026)

## Corrections applied before the queued evaluations run
* `complex_csi_study.py`: the model now switches to eval mode (encoder + fusion; frozen BatchNorm, no Dropout) before
  held-out inference; seeded per fold; **every configuration sees 3 × 200 = 600 packets** (one-stop configurations used
  200); one-stop tokens use three different windows; paired room-bootstrap intervals added. Verified: deterministic
  evaluation, training flags off, distinct windows. Pre-fix copy: `slam_out/complex_csi/complex_csi_study_before_eval_fix.py.txt`.
* `multifrequency_study.py` evaluation: eval mode + seeds; **600 packets in every configuration** (before: 200 / 400 /
  600); channels 1, 6, 11 individually with the same cross-segment attention; D (mean pooling), E (learned gate),
  F (cross-frequency attention) are now different models (before D = F); new frequency × position comparison
  (1 / 3 frequencies × 1 / 3 positions, equal packets, presence and left/right scored separately, room-paired intervals).
  Pre-fix copy: `slam_out/multifrequency/multifrequency_study_before_eval_fix.py.txt`. The render code was not touched.
* Localization re-evaluation (the reviewer's argmax issue) reproduced exactly (`slam_out/adaptive_sensing/localization_reevaluation.json`):
  conditional within 2 m — map only 43.2 %, conventional scorer 45.8 %, candidate FiLM 45.8 %, temporal FiLM 42.7 %,
  shuffled Wi-Fi 41.7 %; presence AUC 0.50 / 0.69 / 0.71 / 0.72 / 0.72. Conclusion unchanged and now properly measured:
  given occupancy, Wi-Fi adds ≤ 2.6 points over the map prior and shuffled Wi-Fi is within the same range. The earlier
  "argmax with EMPTY" within-x numbers are superseded (kept in ablations.json).

## Spatial diversity (reviewer's counts reproduced exactly; `spatial_diversity.json`)
Nearly indistinguishable matched left/right pairs (clean CFR, 1e-5): one central observation 24/72, three at the same
position 22/72, three positions 14/72. Multi-frequency (7 rooms): 12/42 indistinguishable at the centre on channel 11,
**0 rescued** by channels 1 or 6. After the measured ESP32 impairments, pairs whose left/right difference exceeds the
same-position spread (d′ > 1): one position 43 %, three at the same position 37.5 %, three positions 51 % (62.5 % best of
three). Within one scene, receiver position diversity preserves more left/right difference; whether that is LEARNABLE
across rooms is tested by the learned frequency × position comparison (queued) — the earlier learned tests found none.

## Sweep v1 (run before the detailed brief; 72 renders, ~5 GPU min; kept, not used to choose)
* Baseline reproduces the identical-to-empty cases. Muscle-like tissue alone rescues 1/6 weak links; depth 8 rescues 3/6;
  tissue + diffuse (0.5) leaves 1/6 unobservable and passed the v1 rule.
* **Correction (second review)**: v1 used the default 2.400 GHz carrier, another breathing seed and another window, while the
  original renders used 2.462 GHz, the per-scenario breathing seed and the centre window starting at 12 s - so v1 could NOT
  attribute differences to ray sampling. Independently confirmed: the ORIGINAL cache already toggles within one consistent
  render - link 7's five 2 s windows: 3.8e-6, 0.34, 3.8e-6, 3.8e-6, 0.27 (links 8 and 9 also toggle). Sweep v2 stage 0
  reproduces each link exactly (carrier, seed, index, window), checks it against the cache, and diagnoses the toggling
  per 0.5 s segment (valid paths, paths touching the person, frozen body, +-1 / 5 mm, other ray seed).

## Second-review fixes (before the queued runs)
* Complex evaluation: token j draws only from segment j of its observation -> 993 distinct packets per decision in every
  configuration (was 1,000 vs 2,602 across the 5 test views); listening 10 s per decision everywhere, elapsed mission time
  reported separately (three positions add the driving between stops). Folds: 9 room-overlap groups (primary) and 4
  buildings held out (secondary); paired bootstraps over those units.
* Multi-frequency evaluation: same group / building folds; 600 distinct packets per decision in every configuration.
* Spatial diversity: identical aggregation for stationary and moving (mean of per-observation d'): d' > 1 in 44 % (three
  at one spot) vs 51 % (three positions); best of three (optimistic) 49 vs 62.5 %; pooled draws 37.5 vs 9.7 % - the
  "moving helps" signal is weak and depends on aggregation.
* Sweep v2: 2.462 GHz; original breathing and window; candidate convergence (seeds 1-3, rays to 2M) for the actual
  candidates A (4-segment body, average tissue, diffuse 0.2) and B (box, muscle tissue, diffuse 0.5), each ray seed with
  its own matched empty render; GPU budget checked per link; priority order so the budget cut falls on the least important.

## Sweep v2 (queued; starts when the multi-frequency renders finish; budget-guarded at 95 min after a 1-link smoke)
Rule: `rule_v2.txt`. One change at a time: rays 100k–2M, depth 3–10, ray seed 1–3, body box vs 4 segments, material
wood vs muscle-like vs average tissue, diffuse 0 / 0.2 / 0.5, and combined candidates; per link: paths touching the person,
exact / near identity, static amplitude and static complex, amplitude and phase effect, power vs noise, left/right vs
same-position variability (other seed, ESP32 draws), repeat determinism, render time.
