# E2-0 decision report: does a learned CSI × measurement-geometry relation give transferable spatial information?

15 Dec 2026. **Exploratory**: the E1 development data were reused. E1, E1.5 and the E2 research files are unchanged.

**Budget:** 2,611.7 GPU s (**43.5 min of the 45 min maximum**), including 330 s lost to two stopped launches (all in `E2_0_GPU_LEDGER.jsonl`).

**Not done:** no rendering, no new data, no E2-1, no installation, no sealed data, no physical recording.

## 1. Answer

**1. Early geometry conditioning makes a CSI × geometry relation learnable.**
- A planted cue whose position depends on the person's side *and* the Tx direction is learned by architecture **B**, which conditions the per-stop CSI encoder on a learned embedding of where the measurement was taken (FiLM): **0.823** g-balanced accuracy.
- B beats its CSI-only, geometry-only and shuffled-pose controls by **+0.31 to +0.32** (CIs ≥ 0.25).
- The same network with geometry only after compression (A) fails at **0.512**: B − A = **+0.311** (CI 0.268–0.352).
- This is the first measured evidence in the project that knowing where CSI was measured *before* compressing it matters.

**2. With that capable architecture, natural clean CSI still carries no transferable along-route information across unseen building clusters.**
- B scores **0.498** (CI 0.468–0.531). A, C and D score 0.470–0.492.
- All architecture contrasts are null, with no claims after Holm correction.
- Six further CSI representations (CPU linear probes, clean and ESP32), including complex, phase-invariant and static-profile, are all at chance.

**3. The token / cross-stop-Transformer architectures (C, D) failed even the planted control.** They did not fit it at the shared, untuned 1,500-step budget, so their natural results are inconclusive regarding sensing. This is a limitation of this implementation, not evidence against attention.

**Classification:** Outcome C (B: control passes, natural fails); Outcome D for A, C and D.

**Not a claim of physical impossibility.** It applies to:
- along-route side;
- one Tx, three collinear sequential stops, 20 MHz;
- a wood-box body;
- 2 mirrored positions per room;
- simulation only.

## 2. Reviewer corrections, all resolved before training

| reviewer item | resolution |
|---|---|
| Tx-direction imbalance (136/116; per fold 16/52 … 26/48) | **Reproduced exactly.** My earlier "46% balanced" was pooled only. Fixed with a g-stratified balanced metric (any CSI-only rule = 0.5 exactly) and g-balanced training weights. Shortcut baselines were computed (cue-stop-only raw 0.31–0.54 by fold, g-balanced 0.50). Exact cue placement 540/540. |
| Shortcut controls for the planted task | CSI-only (B), geometry-only (B) and shuffled pose (B) were all trained; margins +0.31 to +0.32 |
| If the positive control fails, natural is inconclusive | Applied: A, C and D are labelled inconclusive regarding sensing |
| Parameter fairness | Actual counts 108,066 / 111,674 / 109,665 / 114,209, matched within 4.1% by reducing B's GRU and C/D's feed-forward width before results. All parameters participate in the prediction. |
| A/B and C/D receive the same information | Verified: identical CSI, geometry, maps, packets, listening time, targets, splits, seeds, steps and checkpoint rule |
| Matched shuffled control per architecture | A: run (gain −0.010). B, C, D: not run under AM2-E20 (accuracy < 0.60 means the control cannot change the verdict); written before natural results. Donors saved per fold. |
| Multiple comparisons | Holm over the 4 natural tests and over the 4 contrasts, prespecified |
| B3c presence numbers | Verified: 511/540, 9/144, AUC 0.978, 8-draw means 95.39% / 6.86%. **No weights were saved.** |
| CPU study of untested representations | Done (`cpu_representations.json`). It does not justify a targeted complex-CSI GPU experiment. |
| Real ESP32 study | Pilot and full protocols, recorder, trial planner and QC script prepared and tested on a synthetic session. Not started. |

## 3. Amendments and deviations (dated, written before the results they affect)
- **AM1-E20:** planted shortcut controls only for architectures that reach 0.80.
- **AM2-E20:** matched shuffled controls only for architectures with natural accuracy ≥ 0.60.
- Both were budget-driven. No acceptance criterion changed.
- **Stopped launches:**
  - a slow per-sample cue loop (240 s; vectorized and re-verified exactly);
  - the relaunch stopped to apply AM1-E20 (90 s).
- **Not run (budget):**
  - matched shuffled B/C/D (not decision-relevant under AM2);
  - seed-1 and impaired runs (no promising candidate);
  - natural CSI-only, geometry-only and shuffled-pose controls (not required without a natural signal).

## 4. Significance for the project
- **Positive:** a measured architectural principle. Condition the CSI encoder on the measurement pose and Tx early. That opens learnability of geometry-dependent cues, and it is compatible with the AI-only rule (raw coordinates, learned embedding, no formulas).
- **Negative but informative:** even with that capability, the existing measurement set (2 mirrored positions per room, collinear stops, wood-box body) yields nothing transferable. The bottleneck is the **data and measurement design**, not the learner. E1 data are exhausted for this question.
- **Presence remains the working capability.** B3c, simulated: 94.6% recall at 6.25% false alarms per 30 s mission. Not installed; real-world reliability unknown.

## 5. Recommended next action (see `NEXT_LOCALIZATION_DECISION.md`)
1. **Real ESP32 pilot** (no GPU): about 4.5 h of recording over 2 rooms, when you are ready. Ethics approval first if required.
2. **Body-model sensitivity pilot:** about 30 min rendering plus 5 min training. Needs approval.
3. **Unseen-position pilot:** about 50 min rendering plus 10 min training. Needs approval. It tests whether position is learnable within rooms once positions vary, which is the precondition for E2-1.
4. **No more training on E1 data.** No E2-1 or non-collinear rendering before (1)–(3).

## 6. Files

| file | contents |
|---|---|
| `E2_0_DESIGN_FROZEN.md` | design, including AM1-E20 and AM2-E20 |
| `E2_0_PREFLIGHT_AUDIT.md` | preflight checks |
| `E2_0_RESULTS.json` | all metrics |
| `E2_0_ARCHITECTURE_COMPARISON.md` | tables |
| `E2_0_REPRODUCTION.md` | commands and environment |
| `E2_0_GPU_LEDGER.jsonl` | GPU time |
| `runs/` | predictions, curves, donors |
| `checkpoints/` | 60 state dicts |
| `preflight/` | preflight outputs |
| `cpu_representations.json` | CPU study |
| `E1_5_PRESENCE_BASELINE.md` | B3c record |
| `REAL_ESP32_PILOT_GUIDE.md`, `REAL_ESP32_FULL_VALIDATION.md`, `scripts/real_esp32/` | real-hardware study |
| `NEXT_LOCALIZATION_DECISION.md` | next steps |
