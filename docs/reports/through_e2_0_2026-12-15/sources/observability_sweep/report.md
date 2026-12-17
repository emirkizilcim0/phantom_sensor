> **Superseded 13 Dec 2026 (v6 Phase 1-3):** the walls were closed boxes that double-count Sionna's slab model; the depth / diffuse results below compensated for that. See `slam_out/v6/DECISION_REPORT.md`.

# Simulator observability sweep — decision report (13 Dec 2026)

Development links only; rules written first ([rule_v2.txt](rule_v2.txt)); GPU used ≈ 39 min of the approved ~2 h
(v1 ≈ 5, smoke ≈ 1, v2 ≈ 33). Nothing regenerated, trained or installed. Raw data: `results_v2.jsonl`, `repro_v2.jsonl`.

## 1. Reproduction and the temporal discontinuity
* Each link's original 10 s centre observation was re-rendered with the original settings (2.462 GHz, per-scenario
  breathing seed, window from 12 s, wood box, 200k rays, depth 5, seed 1): max relative difference to the cache
  0 … 6e-5 (GPU floating point; repeats with the same seed are not bit-identical on this GPU, differences ~1e-5).
* **Weak links: no ray path ever touches the person**, in any 0.5 s segment. They are unobservable structurally — no
  modelled propagation path reaches the body — not because of noise.
* **Mechanism of the toggling (link 7: 2 s windows 3.8e-6 / 0.34 / 3.8e-6 / 3.8e-6 / 0.27):** the person effect exists
  exactly in the segments where ONE path touching the body exists (0 → 1 → 0). At the toggle position the effect is stable
  over ±1 / ±5 mm and another ray seed (0.34 → 0.33), so it is not ray-sampling noise: the breathing / lean motion
  (up to ~12 cm) carries the body across a geometric boundary where a single specular path exists. Link 9 toggles with
  ZERO touching paths: the body shadows (removes) a path that exists in the empty room. The simulator's person effect is
  carried by a few discrete specular paths (scattered or blocked by the body) — a consequence of specular-only tracing
  without diffraction around the body and, by default, without diffuse scattering.

## 2. One-change-at-a-time results
| Configuration | Weak unobservable | Strong lost | Seed-stable | L/R > same-position | d′ > 1 (ESP32) | Time |
|---|---|---|---|---|---|---|
| Baseline (wood box, 200k, depth 5) | 6/6 | 2/6* | 11/12 | 6/12 | 7/12 | 1× |
| Tissue material (muscle / average) | 6/6 | 2/6 | 11/12 | 7/12 | 7/12 | ~2× |
| 4-segment body | 6/6 | 2/6 | 12/12 | 7/12 | 4/12 | ~2× |
| Diffuse 0.2 / 0.5 on the person | 5/6 / 3/6 | 1/6 / 0/6 | 9 / 12 | 7 / 8 | 7 / 6 | ~2× |
| Depth 3 / 8 / 10 | 6/6 / 3/6 / **2/6** | 4/6 / 0/6 / **0/6** | 12 / 11 / 11 | 3 / 6 / 6 | 2 / 10 / 9 | ~2.3–2.7× |
| Wood, rays 100k / 500k / 1M / 2M | 6/6 each | 3 / 3 / 2 / 2 | 10 / 10 / 8 / 11 | 3 / 6 / 7 / 9 | 6 / 8 / 7 / 8 | ~2–2.6× |
| Candidate A (segments, avg. tissue, diffuse 0.2) 200k → 2M | 6 → 3/6 | 1 → 0/6 | 9 → 12 | 7 → 9 | 2 → 4 | ~2.2× |
| **Candidate B (muscle box, diffuse 0.5) 200k / 1M / 2M** | 3 / **1 / 1**/6 | 0/6 | 12 / 10 / 11 | 8 / 9 / 9 | 6 / 8 / 8 | ~2.2× |
\* two strong links are "off" in this particular 2 s window because of the toggling above.

## 3. Assessment against the rule
* **Material and body shape alone change nothing**: when no path reaches the body, its material does not matter.
* **Candidate B @ 1M rays** meets presence (1/6, no strong link lost), convergence (1M → 2M unchanged; 10/12 seed-stable)
  and cost (~2.2×). It FAILS criterion (1): diffuse scattering is applied to the PERSON ONLY with an unmeasured
  coefficient (0.5) while walls do not scatter — that selectively makes people easier to see (Task 4). Not recommended
  as is.
* **Depth 10** is the most defensible change (each wall costs two interactions, so depth 5 drops real through-wall paths
  that reach the person): presence 2/6, no strong link lost, seed-stable 11/12, ~2.5×. Its ray-count convergence was NOT
  tested in this sweep, so criterion (2) is only partly met.
* **Position observability** (reported separately, not used to choose): the left/right difference exceeds same-position
  variability on 6/12 links at baseline, 9/12 for candidate B, 6/12 at depth 10; d′ > 1 after the measured ESP32 model on
  7/12 → 8–10/12. Within one scene the simulator can make left/right distinguishable more often; whether that is
  learnable across rooms is a separate (so far negative) question.
* **Verdict: no configuration meets all four criteria yet.** The recommended configuration to TEST next (not to
  regenerate with) is: depth 10, 1M rays, muscle-like tissue, and diffuse scattering applied to ALL surfaces (walls,
  furniture, person) with one literature-typical coefficient rather than to the person alone — plus its seed / ray
  convergence. Estimated ≈ 25 GPU min on the same 12 links.

## 4. Remaining simulator-to-real limits
No diffraction around the body; the person is a box (or four boxes) with homogeneous tissue; breathing is rigid-body
motion; scattering coefficients are not measured for these walls; no real ESP32 recording of a hidden person behind a
wall at known positions exists to validate any of this — the 3DO / HALOC data are line-of-sight-ish rooms without
published transmitter / receiver positions.

## 5. Cost of regenerating training data (if a configuration later passes)
Render time ≈ 2.5× baseline. The full development + training mission set (≈ 400 missions) took ≈ 12 GPU h to render at
baseline → ≈ 30 GPU h; a focused set (the 24 three-stop rooms + 26 never-seen missions + a 25-position bank for 20
scenarios) ≈ 6–8 GPU h.
