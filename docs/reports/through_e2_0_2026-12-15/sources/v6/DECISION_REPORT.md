# Kiroshi Optics v6 — consolidated decision report after Phase 3 (13 Dec 2026)

**Status: STOPPED for your review.** Nothing was regenerated, trained or installed. No checkpoint, cache or sealed
set was touched. All new outputs are under `slam_out/v6/`. GPU used: ≈ 48 of the 75 approved minutes.

Details:
* [Phase 1](phase1_geometry_audit/report.md)
* [Phase 2](phase2_simulator/report.md)
* [Phase 3](phase3_observability/report.md)
* [Learned physical relationships](research/learned_physical_relationships.md)
* Multi-frequency verdict: `slam_out/multifrequency/verdict.txt`

## 1. Confirmed
* **The wall double-counting is real.** Our closed wall boxes apply Sionna's full slab transmission at every face:
  * 2 transmissions per wall instead of 1, an extra +2.5 / +3.1 / +7.8 dB per wall for plasterboard / brick /
    concrete at normal incidence;
  * ≈ 2.5 surface interactions per physical wall in real rooms;
  * twice the interaction depth.
  
  Phase 1 rule: **CONFIRMED**. Room effect beyond seed variability on 11/12 links.
* **It caused most of the "unobservable hidden person" problem.**
  * Corrected walls at the original depth 5: 2/6 weak links unobservable, against 6/6 with boxes.
  * At depth 10: 0/6, with no strong link lost, 1/60 windows unobservable, ray- and seed-converged, and **cheaper**
    (0.6× the render time).
  * This configuration (E) is the first to meet all four pre-written rule_v2 criteria.
* **The person model is a second, independent defect.** The wood box is transparent and casts no shadow (+2.6 dB on
  the axis). A tissue box blocks totally; Sionna has first-order diffraction only.
* **A perfectly still person produces no reference-free signal.** Breathing alone does: 11/12 links. Leans are not
  needed.
* **0.5 s render segments create a 2 Hz discontinuity artefact** (44× larger jumps at segment boundaries).
* **The corrected-geometry placement bug** (`SceneObject(position=…)` moves a world-coordinate mesh) was real. It
  was caught by the Codex review before any reported result used it. Version `v6-centreline-1` is quarantined;
  load-time tests now guard against it.

## 2. Disproved
* **My earlier v1 claim of ray-sampling noise** was already retracted. Phase 3 shows the toggling came from discrete
  path availability under depth starvation, now removed.
* **"More depth" or "person-only diffuse scattering" as the fix.** Both compensated for the geometry error. Candidate
  B's person-only scattering is unnecessary and should not be used.
* **The muscle box (F) as the body model.** It is opaque with a total null behind it: rejected even though it gives
  the strongest signals.

## 3. Uncertain
* **Which body model to use.** Tissue cross-plates + edge diffraction (G) give a finite 7–9 dB shadow but need
  ≥ 1M rays (39% drift from 200k), and no measured mid-link body-shadow number verified them.
* **Whether any of this matches reality.** There is no real through-wall recording of a hidden person at known
  positions on our hardware.
* **Whether within-scene separability is learnable across rooms.** The corrected simulator separates left/right
  within a scene at one position (d′ > 1 on 11/12 pairs), but that is not cross-room learnability.
* **Diffuse scattering:** no verified published coefficient, so it was not used.
* **S3DIS rasters that draw both wall faces** may still double-count some walls in either model.

## 4. Do the previous simulator's results stand?
They are **limited, not invalidated**: each is true of the data it was measured on. But for weak links that data
contained no path touching the person, so the following cannot be read as statements about the physics or about
learnability:
* ≈ 51% of occupied observations identical to empty;
* ≈ 47% of three-position sequences with no person effect;
* the depth-8/10 and candidate-B gains;
* complex CSI at chance;
* multi-frequency at chance (rule: **FAIL**, best +2.1 points over a single channel, CI [−3.7, +7.6]);
* three-stop localization at 50.7%;
* the late-FiLM negative.

On the corrected simulator: 0/60 windows are exactly identical to empty, and 1/60 are unobservable.

The presence gains (three stops 0.699 vs 0.623 AUC; learned accumulator F1 0.732) were also measured on the old
physics.

Installed v4 and all real-data results (3DO, HALOC, the ESP32 parsing and impairment measurements) are unaffected.
v4's simulated-test numbers reflect the old physics.

## 5. Does the corrected simulator improve hidden-person observability?
**Yes, substantially and credibly, as a simulator statement.**
* Presence: 6/6 → 0/6 weak links unobservable (E).
* Spatial separability within a scene after the ESP32 model: d′ > 1 in 34/60 → 58/60 windows.
* Converged, seed-stable, and robust across all five motion windows.
* **Credibly** means: consistent with the solver's documented assumptions, numerically converged, and not obtained by
  person-specific tricks. It does **not** mean validated against real measurements.

## 6. Does learned localization deserve another experiment?
**Yes, exactly one, small and decisive: E1** (research report §8). The earlier negatives cannot rule it out, because
the information wasn't in the old data.

E1 can disprove it cheaply: a small shared per-stop encoder + GRU on matched left/right pairs, held-out room groups,
against map-only, geometry-only, shuffled-CSI, shuffled-pose and pair-swap controls. If it fails, no architecture
upgrade (early FiLM, contrastive, forward/inverse models) is justified.

## 7. Reusable
**Unchanged and reusable:**
* LiDAR detector and scan cleaner, SLAM, navigation;
* mission generator and trajectories, never-seen visibility audit;
* sealed confirmation sets;
* the corrected Espressif CSI parsing, the measured ESP32 impairment model, real 3DO / HALOC data;
* evaluation and statistics code (folds, paired bootstrap, controls);
* the strict-candidate code (random init, no detour).

**Must be re-rendered for any spatial training:** every simulated CSI cache (radio part), and the dependent Wi-Fi
embeddings and fusion caches.

**Baselines only:** v4 / v5e Wi-Fi checkpoints (old physics and inherited detour supervision).

## 8. Expected GPU cost of the next phase (needs your approval)
Measured per-trace times on this GPU.
* **Pilot E1 rendering:** E at 500k with 0.25 s segments on all 24 development rooms (≈ 2.4–4.2 h), plus G at 1M
  and the old box walls on one third of the rooms (≈ 2.4–4 h and ≈ 0.5 h). Total **≈ 5–9 GPU h**.
* **Training E1–E3:** ≈ 2 GPU h.
* **Full-mission regeneration:** ≈ 7–40+ GPU h depending on the configuration. **Not recommended now.**

## 9. Recommended next action
1. **Review and approve (or change) the simulator decision:** corrected centre-line walls, depth 10, 500k rays,
   ≤ 0.25 s segments; body model E vs G for the primary data.
2. **Approve freezing the Phase 4 E1 acceptance criteria** before any rendering:
   * ≥ 60% balanced left/right;
   * ≥ 5 points over the strongest control, with the paired CI above 0;
   * a within-2 m gain over map-only and shuffled-CSI.
3. **Then the E1 pilot (≈ 5–9 GPU h rendering + 0.5 h training).** Development rooms only; sealed buildings
   untouched.
4. In parallel, at no GPU cost: arrange **one real through-wall recording** (consenting participant, marked
   positions, robot at three stops, no empty reference used by any model). It is the only way any simulator choice
   can be validated.

Challenge to everyone's assumptions, including mine:
* **The reviewer was right about the walls**, but the person model and the segmentation artefact are equally
  important and were not in the brief.
* **My corrected simulator now makes left/right look easy within a scene.** That should be treated with suspicion
  until a cross-room learned test and a real recording agree.
