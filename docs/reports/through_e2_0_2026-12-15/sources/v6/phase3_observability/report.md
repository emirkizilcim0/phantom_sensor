# v6 Phase 3 — controlled observability and convergence (13 Dec 2026)

**Scope:** the 12 frozen development links (`slam_out/observability_sweep/links.json`), with the weak/strong labels
kept from the old baseline. Kept identical in every configuration:
* original carrier (2.462 GHz);
* original scenario index and per-scenario breathing trajectory;
* original partner position, Tx and Rx stops;
* the 10 s centre observation from packet 1200.

Acceptance criteria are the unchanged `rule_v2.txt`, applied on window 0 (the v2 window). All five windows are
reported as well.

**Data:**
* `../phase1_geometry_audit/room.jsonl` (A–E) and `candidates.jsonl` (F, G0, G);
* `convergence.jsonl`, `motion.jsonl`, `multistop/`;
* summaries in `summary_*.json`.

Scripts: `v6_geometry_audit.py`, `v6_summarize.py`. Radio geometry `v6-centreline-2`.
**GPU used for v6:** ≈ 48 of the 75 approved minutes, including smoke tests, two stopped runs and the invalid
placement run.

## 1. Final simulator verdict
* **Adopt the corrected wall geometry** (one centre-line surface per wall, Sionna's documented model) **at depth 10.**
  * With the original person model (config E) it is the first configuration to meet **all four rule_v2 criteria**:
    1. physically justified (documented solver model; depth and rays are numerical settings);
    2. converged;
    3. 0/6 weak links unobservable, no strong link lost;
    4. **0.6×** the current render time.
  * Use **500k rays**: the person effect is within 5% (median) of 1M.
* **The person model is the remaining open decision.**
  * **The current wood box is physically wrong.** It is transparent and casts no shadow (Phase 2.2).
  * **The muscle box (F) is also wrong.** It blocks totally, with no field behind it, and produces the largest
    effects (median d′ 7.6, person power +15 dB). It makes detection *easier* for an unphysical reason, so it is
    **rejected** under Task 3.7.
  * **The muscle cross-plates + edge diffraction (G) are the most defensible body**: a finite, smooth shadow of
    7–9 dB. But they need **≥ 1M rays**: the effect drifts 39% from 200k to 1M and 20% from 500k to 1M. That costs
    ≈ 1.8–3× the current baseline.
  * The plate approximation and the shadow depth are **not validated** against a measured mid-link body-shadow
    figure.
* **Diffuse scattering (H): not tested.** I could not verify a published scattering coefficient for these wall
  types in this pass (Degli-Esposti et al. 2007 is the right source, but its values weren't checked). Under the
  "require defensible parameters" rule it stays off. Combined candidate I = corrected walls + G body + diffraction;
  there is no diffuse component.

## 2. Numerical convergence (12 links, windows 0 and 2, matched empty per ray count and seed)
| | E: centre-line, wood box | G: centre-line, muscle cross-plates + diffraction |
|---|---|---|
| Presence class change 200k → 1M (window 0) | 0 links | 0 links |
| Person effect, median (P90) relative change 200k → 1M | 15% (39%) | 39% (67%) |
| Person effect, median (P90) relative change 500k → 1M | **5% (19%)** | 20% (36%) |
| Empty-room power change 200k → 1M / 500k → 1M | 0.32 / 0.20 dB | 1.43 / 0.65 dB |
| Left/right difference change 500k → 1M | 5% | 16% |
| Ray-seed change < the effect itself (links, both windows) | 12/12 at 200k, 500k and 1M | 12/12 / 11/12 / 12/12 |
| Same presence class across seeds (windows) | 24/24, 24/24, 23/24 | 24/24 at every ray count |
| Left/right difference > same-position ray-seed variability, 200k, 10 s | 52/60 windows | **13/60 windows** |

* **E is converged.**
* **G passes the rule's wording** (≤ 1 class change, ≥ 10/12 seed-stable) **but is not quantitatively converged
  below 1M rays.** At 200k, a different ray seed changes G's signal about as much as moving the person to the
  matched opposite side, so G at 200k must not be used for spatial data.
* **Repeated identical renders** are not bit-identical on this GPU (≈ 1e-5 relative, measured in v2). That is far
  below the effects studied (median person effect 0.07–0.16).

## 3. Presence observability (rule_v2, window 0; 10 s in brackets)
| Config | Weak unobservable | Strong lost | Unobservable windows | Exactly identical windows | Links with a path touching the person | Person power vs 2% noise | Time per link |
|---|---|---|---|---|---|---|---|
| A boxes, depth 5 (current) | 6/6 | 2/6 | 37/60 | 5 | 5/12 | −70.6 dB | 12.4 s |
| B boxes, depth 10 | 2/6 | 0/6 | 9/60 | 0 | 12/12 | +6.6 dB | 11.6 s |
| C centre-line, depth 5 | 2/6 | 0/6 | 11/60 | 3 | 11/12 | +10.1 dB | 6.4 s |
| D centre-line, depth 8 | 1/6 | 0/6 | 3/60 | 0 | 12/12 | +11.5 dB | 7.9 s |
| **E centre-line, depth 10** | **0/6** | **0/6** | 1/60 | 0 | 12/12 | +11.3 dB | **7.7 s** |
| F + muscle box (rejected) | 0/6 | 0/6 | 0/60 | 0 | 12/12 | +15.0 dB | 7.8 s |
| G0 + edge diffraction (wood box) | 0/6 | 0/6 | 0/60 | 0 | 12/12 | +9.5 dB | 19.5 s |
| G + muscle cross-plates + diffraction | 0/6 | 0/6 | 0/60 | 0 | 12/12 | +6.4 dB | 26.3 s* |

\* Includes extra seed renders; 200k rays.

**Motion realism (E, window 0, 12 links):**
| Motion | Effect vs empty (offline only) | Temporal variation (what a reference-free model sees) | Static amplitude |
|---|---|---|---|
| Completely stationary | 0.086 | **1.7e-6** | **11/12** |
| Breathing only (0.5–1.5 cm) | 0.091 | 0.018 | 1/12 |
| Breathing + small shifts | 0.093 | 0.027 | 1/12 |
| Original (+ occasional 5–12 cm lean) | 0.105 | 0.028 | 0/12 |
| Doubled lean | 0.131 | 0.048 | 0/12 |
| Walking 0.5 m/s | 0.224 | 0.059 | 0/12 |

* **A perfectly still person is invisible without an empty reference.** Only an offline empty comparison sees one,
  and that is forbidden as an input.
* **Breathing alone gives a reference-free modulation on 11/12 links.** The leans add about 50% of variation but
  are not what makes the person detectable.
* **Caveat:** "breathing" here is a 0.5–1.5 cm lateral translation of the whole body, not chest-wall motion. It may
  overstate the real breathing signal.

**Rendering segmentation artefact:**
* With 0.5 s render segments, CSI jumps at segment boundaries are **44× larger** than packet-to-packet steps within
  a segment (median 0.046 vs 0.0018). The path set only changes at boundaries; inside a segment, motion is a
  velocity extrapolation.
* With 0.1 s segments the ratio is about 5×, and the 0.5 s render differs from the 0.1 s render by up to 10%.
* This is a **2 Hz artefact a temporal network could learn.** It inflates "breathing" band content in every
  historical render.
* Any regeneration should use ≤ 0.25 s segments (≈ 2× trace calls) or add a control that moves the segment
  boundaries.

## 4. Spatial observability (diagnostic, not localization accuracy)
* **Matched left/right difference vs same-position ray-seed variability:** A 31/60, C 52/60, E 52/60, G 13/60
  (G at 200k; see §2).
* **d′ > 1 after the measured ESP32 impairments**, per 2 s window over 10 s: A 34/60, B 42/60, C 46/60, D 54/60,
  E 58/60, F 53/60, G0 53/60, G 49/60.

**One vs three positions (E; same aggregation as the earlier `spatial_diversity_check.py`):**
| | Old simulator (box walls) | Corrected (E) |
|---|---|---|
| One position, d′ > 1 | 0.431 | **0.917** |
| Three repeats at one position (mean d′) | 0.444 | 0.917 |
| Three different positions (mean d′) | 0.514 | 0.917 |
| Best of 3, different positions (optimistic) | 0.625 | 1.000 |
| Pooled draws, different positions | 0.097 | 0.000 |

* **Within one scene, left/right is now separable at a single position**, and extra positions add nothing to this
  diagnostic: it is at its ceiling.
* "Pooled" mixes different positions' signatures, so it is not a fusion estimate.
* **None of this says a network can learn left/right across rooms.** The mapping from CSI signature to side differs
  in every room, and these d′ values use only the impairment draws as noise, with no environmental uncertainty.
  That is the Phase 4 question.

**Robust across motion windows:** E's results hold in all five 2 s windows. 1/60 windows was unobservable, against
37/60 for A, which toggled from window to window.

## 5. Remaining realism limits
* the single-surface model (no deflection; glancing corner contacts);
* S3DIS rasters that draw both wall faces;
* first-order diffraction only;
* the body as rigid plates or a box moved by translation;
* ITU / literature materials, never measured in these buildings;
* no ceiling;
* furniture boxes;
* the 0.5 s segmentation artefact;
* no real through-wall recording of a hidden person at known positions on our hardware, so **no real-world claim is
  possible**.

## 6. Estimated regeneration cost (measured per-trace times on this GPU)
A Phase 4 E1 dataset: 24 rooms × 2 Tx × 8 hidden positions × 3 stops × 10 s + 144 empty ≈ 1,300 ten-second
observations.

The ranges below come from measured per-link times for 8 s of rendered signal plus a matched empty render. The low
end is a repeat render of an already-built scene (seed 101); the high end is the first render after building it.
* E at 500k: 2.6–4.65 s per 8 s of signal.
* G at 1M: 8.0–13.3 s per 8 s of signal.

| Option | ≈ per 10 s observation | E1 dataset (≈ 1,300 observations) |
|---|---|---|
| E (corrected walls, wood box) 500k, 0.5 s segments | 3.3–5.8 s | ≈ 1.2–2.1 GPU h |
| E 500k, 0.25 s segments (≈ 2× trace calls) | 6.5–11.6 s | ≈ 2.4–4.2 GPU h |
| G (cross-plates + diffraction) 1M, 0.5 s segments | 10–17 s | ≈ 3.6–6.0 GPU h |
| G 1M, 0.25 s segments | 20–33 s | ≈ 7–12 GPU h |

The full mission set (≈ 400 missions; ≈ 12 GPU h at the old baseline) would cost roughly 7–12 h (E) to 40+ h
(G, 0.25 s). **Not recommended before E1 is positive.**

## 7. Recommendation for Phase 4 (requires your approval)
Run **only E1** (`../research/learned_physical_relationships.md` §8, §12): the learnability of reference-free
multi-stop spatial evidence on matched left/right pairs, held-out room groups, with the five controls.
* **Recommended pilot:**
  * **E at 500k with 0.25 s segments on all 24 development rooms** (≈ 2.4–4.2 GPU h). This is the learnability
    test itself.
  * The **same scenarios with G at 1M on one third of the rooms** (≈ 2.4–4 GPU h), as the body-model sensitivity
    check.
  * The **same third with the old box walls** (≈ 0.5 GPU h), as the original-vs-corrected control.
  * Total ≈ **5–9 GPU h of rendering + ≈ 0.5 GPU h of training**.
* **If E1 is negative on E, stop.** The G subset then shows whether the body model could have changed that; render
  more G only if it does.
* **Full G at 0.25 s for all rooms** (≈ 7–12 GPU h) only if the G subset differs materially from E.
* **Before E1, freeze the Phase 4 acceptance criteria:**
  * ≥ 60% balanced left/right;
  * ≥ 5 points over the strongest control, with the paired CI above 0;
  * a within-2 m gain over both map-only and shuffled-CSI.
