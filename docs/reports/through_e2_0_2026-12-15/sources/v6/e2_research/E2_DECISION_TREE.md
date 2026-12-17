# E2 decision tree, conditional on the final E1.5 outcome

**Final placement (19:55, 14 Dec 2026, from `../e1_5/evaluation.json`): Scenario C confirmed**

| check | result |
|---|---|
| Planted cue learned and generalized | **yes**: 0.994, CI 0.987–1.0 |
| Clean natural CSI, 25 Hz | 0.474 (fails) |
| Impaired natural CSI | 0.506 (fails) |
| Clean natural CSI, 100 Hz | 0.488 (fails) |
| Seed 1 replicates | clean 0.510, impaired 0.504, shuffled control 0.496 |

**→ Scenario C.**

## Scenario A: the network cannot learn the planted signal

**Status: ruled out after AM1.** It did apply to the E1 representation: P failed and was fixed.

**What it means.** The cause is a pipeline, representation or optimization defect.

**Next steps**
1. Audit the representation and normalization: done, defect D-1 found.
2. Add a positive control to every future experiment.
3. Do not render anything until P passes.

**Lesson kept for E2.** Every new architecture must pass the planted controls, both the plain one and the geometry-conditional one, before its natural-data result is interpreted.

## Scenario B: P learned, clean natural CSI passes, impaired fails

**What it means.** The receiver hardware is the bottleneck.

**Next steps**
1. Run the impairment ablation (E1.5 C5–C8, already coded) to find which impairment dominates.
2. Try learned robustness:
   - train with fresh draws;
   - learned denoising front end;
   - longer listening at the same total mission time, if the per-stop signal accumulates.
3. Real-hardware characterization of the dominant impairment (`REAL_WORLD_VALIDATION.md` part 1).
4. Only then, the architecture stage E2-0.

**Do not weaken the noise model to pass.**

## Scenario C: P learned, clean and impaired natural CSI both fail ← current

**What it means.** The learner can extract a weak cue that is consistent across rooms. For along-route side with this route, body model and dataset, the natural cue is within-scene only (A2/A4: 97–100%), with no transferable component (49.6% proximity agreement).

The limitation is **identifiability and diversity**, not hardware noise and not network capacity.

**Recommendations, in order**
1. **E2-0 factorial on clean CSI** (about 25 GPU min, no rendering).
   - This is the cheapest decisive test of whether early geometry conditioning or cross-stop tokens open a transferable route that the GRU misses.
   - Expected outcome (J): null. A null here closes the architecture question for this data.
2. **Stop investing in architectures for mirror-pair along-route side.** The existing data contain 2 mirrored positions per room and cannot support 2D localization or within-room generalization.
3. **New data for the real objective, on approval:**
   - arbitrary 2D positions (≥ 8 per room, both sides of the route, 1.5–4 m);
   - non-collinear routes (L or triangle) on the same positions, paired with straight routes;
   - a breathing **and** micro-motion body with a realistic material (the wood box is weakly scattering; H10).

   Start with the minimal option, about 4 GPU-h of rendering. Gate the L and triangle routes on the straight-route arbitrary-position result.
4. **Real hardware in parallel** (no GPU): test whether real ESP32 CSI shows a proximity-consistent modulation (near stop stronger) that the simulator lacks. If real data show a transferable cue, the simulator is the limiting factor (H10).
5. **Keep presence as the deliverable that works**, reported strictly as presence. It is never presented as localization.

## Scenario D: natural CSI provides measurable spatial information (≥ 0.60 and gain ≥ 0.05, CI lower bound > 0)

**Next steps**
1. Replicate with seed 1. Check the pair swap, now that contexts differ.
2. Build the smallest change that improves it: E2-0 factorial on impaired CSI, then the pair-difference loss.
3. Move to 2D: hierarchical heatmap on arbitrary-position data (render on approval).
4. Confirm on buildings rendered after the design freeze.

## Branch summary

```
P learned? ── no ──> A: fix pipeline (done for E1 rep)
   │yes
clean natural ≥ 0.60? ── yes ──> impaired ≥ 0.60? ── yes ──> D
   │no                                │no
   │                                  └──> B
   └──> C (current): E2-0 clean factorial (25 min) -> if null: new data (arbitrary 2D + non-collinear) + real ESP32 check
```
