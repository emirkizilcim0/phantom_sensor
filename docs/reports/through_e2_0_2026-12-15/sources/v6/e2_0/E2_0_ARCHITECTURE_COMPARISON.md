# E2-0 architecture comparison (exploratory; E1 development data; clean 25 Hz AM1 CSI; seed 0)

**Setup**
- 252 pairs, 56 clusters, 5 cluster folds.
- 95% cluster-bootstrap CIs (10,000 resamples).
- Holm correction as frozen.
- GPU: 2,611.7 s (43.5 min) of 45 min.
- Source: `E2_0_RESULTS.json`.

## 1. Planted geometry-conditional control: can the architecture learn a CSI × geometry relation?

The cue's stop depends on side **and** Tx direction; primary metric is g-balanced accuracy.

| arch | params | g-balanced acc | raw bal. acc (95% CI) | g=1 / g=0 | training acc (best checkpoint, per fold) | status |
|---|---|---|---|---|---|---|
| A: pooled, late | 108,066 | 0.512 | 0.506 (0.465–0.543) | 0.59 / 0.43 | 0.59–0.73 | not capable |
| **B: pooled, early FiLM** | 111,674 | **0.823** | 0.825 (0.773–0.871) | **0.80 / 0.85** | 0.89–0.99 | **CAPABLE** |
| C: tokens, late | 109,665 | 0.456 | 0.458 (0.425–0.488) | 0.43 / 0.49 | 0.60–0.80 | not capable |
| D: tokens, early additive | 114,209 | 0.501 | 0.502 (0.460–0.541) | 0.48 / 0.52 | 0.62–0.77 | not capable |

**B's shortcut controls** (same architecture, g-balanced):

| control | score | B's margin (95% CI) |
|---|---|---|
| CSI only | 0.517 | **+0.306** (0.259–0.353) |
| geometry only | 0.500 | **+0.323** (0.270–0.370) |
| shuffled pose | 0.514 | **+0.310** (0.253–0.364) |

- All three margins are ≥ 0.20 with CI lower bound > 0. Solving the task genuinely requires the relationship between CSI and geometry.
- B holds up across strata: 0.74–0.89 in every subgroup (S3DIS 0.89, procedural 0.80; B 0.85, L 0.80; every wall type 0.81–0.87).

**Planted contrasts (descriptive)**

| contrast | difference (95% CI) |
|---|---|
| **B − A** | **+0.311** (0.268–0.352) |
| D − C | +0.045 (−0.001 to 0.089) |
| C − A | −0.056 (−0.099 to −0.010) |
| D − B | −0.323 (−0.379 to −0.265) |

**Reading**
- **Early geometry conditioning (FiLM inside the per-stop encoder) is what makes a geometry-conditional cue learnable in the pooled family.** With geometry only at the GRU, the same network fails (A, 0.51).
- This is the first **measured** support in this project for the reviewer's hypothesis that the network benefits from knowing where CSI was measured *before* compressing it. It holds **for a planted relation**.
- The token architectures failed even the planted control. Their training accuracy is only 0.6–0.8, so they did not fit the cue at the shared 1,500-step, untuned budget.
- That is an **optimization/architecture limitation of this C/D implementation and budget**. It is *not* evidence against tokens or cross-stop attention in general, and *not* evidence about sensing.

## 2. Natural clean CSI: transferable along-route side information?

| arch | bal. acc (95% CI) | pair ordering | same decision | matched shuffled | gain (95% CI) | verdict | sensing interpretation |
|---|---|---|---|---|---|---|---|
| A | 0.492 (0.458–0.526) | 0.448 | 0.67 | 0.502 | −0.010 (−0.056 to 0.034) | NO SIGNAL | inconclusive (positive control failed) |
| **B** | **0.498** (0.468–0.531) | 0.421 | 0.72 | not run (AM2-E20) | — | **NO SIGNAL** (< 0.60) | **valid** (positive control passed) |
| C | 0.474 (0.431–0.520) | 0.417 | 0.58 | not run | — | NO SIGNAL | inconclusive |
| D | 0.470 (0.438–0.506) | 0.425 | 0.62 | not run | — | NO SIGNAL | inconclusive |

**Natural contrasts, Holm over 4: no claims**

| contrast | difference (95% CI) |
|---|---|
| B − A | +0.006 (−0.021 to 0.034) |
| D − C | −0.004 (−0.049 to 0.040) |
| C − A | −0.018 (−0.068 to 0.037) |
| D − B | −0.028 (−0.065 to 0.014) |

**Strata**
- All natural strata are at chance (0.40–0.55, n = 52–200 pairs each).
- This holds for S3DIS and procedural, B and L, Tx placement, wall material, stop spacing, person distance, Tx distance, and approach.
- B's best tertile (Tx near) is 0.55, inside chance variation.

**Training dynamics**
- Training loss reaches about 0 late in every natural run, but validation loss is lowest at steps 100–200.
- The selected checkpoints therefore have training accuracy of only 0.56–0.79. This is memorization of training rooms with no validation transfer, the same signature as E1.5.

**Gradient flow**
- Every module receives gradient (step-100 norms: CSI front ends 0.3–3.7, GRU/Transformer 0.2–2.6).
- B's FiLM weights start at zero and grow (geometry-MLP gradient 0.00 at step 100 by construction). In the planted run they reach a useful modulation: B's best checkpoint is at step 600, with validation accuracy 0.91–0.94.

**Counterfactual swap**
- Partner CSI in the member's own context changes the prediction by 0.04–0.21 (flip rate 0.28–0.42) on natural data, and by 0.72 (flip 0.78) for planted B.
- In E1 pairs both members share an identical context, so the swap reproduces the partner's own prediction. "Moves toward partner" (0.97 in every run) is degenerate; only the size of the change is informative.

## 3. Representations not tested by E1.5 (CPU, `cpu_representations.json`)

Linear learned probes, cross-room 5-fold. Regularization was chosen on validation only.

| representation | clean | ESP32 draw 16 |
|---|---|---|
| AM1 dynamic std per subcarrier | 0.502 (0.461–0.541) | 0.462 (0.421–0.506) |
| static profile (time-mean, includes person shadow) | 0.506 (0.465–0.544) | 0.484 (0.447–0.524) |
| complex dynamics (amplitude + phase) | 0.506 (0.461–0.548) | 0.528 (0.493–0.565) |
| phase-invariant second-order cross-subcarrier products | 0.510 (0.469–0.548) | 0.524 (0.475–0.568) |
| subcarrier-group temporal correlations | 0.518 (0.467–0.565) | 0.478 (0.440–0.515) |
| band powers (0.1–0.5, 0.5–1.5, 1.5–5 Hz) | 0.486 (0.448–0.529) | 0.464 (0.422–0.502) |

- Every CI includes 0.5.
- **Limitation:** these are summary statistics with linear models. They cannot capture nonlinear temporal structure.
- Even so, a phase-including or static-profile representation shows no hint of transferable side information on corrected geometry. **A targeted complex-CSI GPU experiment is not justified by this evidence.**

## 4. Multiple comparisons
- **Prespecified:** Holm over 4 natural-signal tests and over 4 architecture contrasts (one-sided bootstrap p, family α = 0.05).
- **Outcome:** no test came near significance, so the corrections do not change any conclusion.
- Planted contrasts are descriptive only, and B − A is far from zero at any correction level.
