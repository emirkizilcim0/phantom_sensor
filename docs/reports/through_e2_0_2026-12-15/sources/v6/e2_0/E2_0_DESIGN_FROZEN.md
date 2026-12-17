# E2-0 design (FROZEN 15 Dec 2026, before any E2-0 training)

**Status**
- Exploratory. The E1 development data have been inspected repeatedly.
- E1, E1.5 and the E2 research files are preserved unchanged.
- Approval: user message of 15 Dec. GPU hard maximum **45 min** (ledger `E2_0_GPU_LEDGER.jsonl`); a run that would pass 2,550 s is not started.

**Not done:** no new simulation data, E2-1, rendering, installation, sealed data or physical recordings.

**Question.** Does a learned relationship between CSI and *where it was measured* (stop pose, Tx, time) provide transferable along-route information about a never-seen person in unseen buildings?

Success on this binary task would **not** be 2D localization.

## 1. Data, partitions, training (identical for every run)

**Data**
- E1 Stage-1 missions, using the E1.5 caches.
- AM1 dynamic stream (`e20_lab.dyn`, identical to E1.5 `rep="dyn"`).
- **Clean 25 Hz CSI**, 4-packet mean of the noiseless render. ESP32-impaired data (cached E1 draws) only for a promising candidate.

**Partitions**
- E1 `folds.json`: 63 clusters, 5 cluster folds.
- Test fold k, validation (k+1) mod 5, training the rest.
- Training and validation use occupied missions only, since the task is side.

**Optimization**
- Side BCE, 1,500 steps, batch 32, AdamW at 2e-3 with OneCycle, weight decay 1e-4.
- Checkpoint: lowest validation side BCE (draws 16 and 17; clean data are deterministic).
- **No hyperparameter tuning**: one fixed setting for all architectures.

**Seed policy.** Seed 0 for every run. Seed 1 only for a promising candidate (§6).

**Saved per fold**
- the checkpoint state dict;
- test, validation and training-subset predictions;
- donors of shuffled controls;
- curves every 100 steps (training loss, validation loss, validation accuracy, per-module gradient norms);
- training time;
- counterfactual-swap results.

## 2. Architectures (actual parameter counts, all participating in the prediction; `preflight/param_audit.json`)

| | geometry late | geometry early (+ late) |
|---|---|---|
| **pooled per-stop CSI + GRU** | **A** 108,066 (E1.5 reference family; GRU 96) | **B** 111,674 (+3.3%): FiLM from a learned per-stop geometry embedding (5→32→32) inside all 3 encoder blocks, initialized to identity; GRU 88 |
| **30 temporal tokens + cross-stop Transformer** | **C** 109,665: 52→16 learned subcarrier mixing; 1 s patches → 64-d tokens; learned time and stop embeddings; 2-layer pre-norm Transformer (4 heads, FF 112); geometry and maps join after the Transformer | **D** 114,209 (+4.1% vs C): C plus a learned per-stop geometry embedding (5→64→64) **added to every CSI token before any compression** |

**Inputs (identical for all four)**
- Per stop: CSI [250 × 52]; geometry [stop x, stop y, Tx x, Tx y, end time], route frame, scaled as in E1; LiDAR map at the end of the stop.
- Raw coordinates only, with no distances, propagation terms or formulas.

**Documented differences, fixed before results**
- **Isolating geometry timing.** B = A plus early access (late access kept), and D = C plus early access (late access kept). So B−A and D−C isolate *adding early geometry conditioning*.
- **Where "late" sits differs between rows.**
  - A/B: geometry enters the GRU, i.e. after per-stop compression but before cross-stop integration.
  - C/D: geometry enters after the cross-stop Transformer.
  - C−A and D−B therefore compare whole encoder families (tokens and attention, plus this placement), not attention alone.
- **Capacity matching** (all within 5%; no unused parameters added):
  - A is kept as the exact E1.5 reference.
  - B's GRU is reduced 96 → 88.
  - C/D's feed-forward width is reduced 128 → 112.

## 3. Corrected geometry-conditional planted control (reviewer findings verified: `preflight/tx_direction_check.json`)

**Geometry bit.** g = Tx closer to stop 3 than to stop 1. This holds in 116 of 252 pairs; by fold 16/52, 24/52, 28/52, 22/48 and 26/48 (maximum imbalance 0.19). The alternative bit (Tx left of route) is equally imbalanced, so g is kept.

**Cue**
- 1% depth, 0.25 Hz, zero-mean across subcarriers.
- Added to the clean CFR at **stop 3 if side == g, otherwise stop 1**, for occupied missions only.

**Exact placement check.** Through the real `Ctx2.csi` path, comparing CSI with and without the cue:
- 540/540 occupied missions are correct;
- 144/144 empty missions are untouched.

A fixed linear matched filter detects the cue stop in only 89.9% of clean missions, because natural ~0.25 Hz breathing competes. The task is not trivial.

**Balancing**
- **Primary metric: g-stratified balanced accuracy**, the mean of balanced accuracy within g = 0 and g = 1 pairs. Under this metric **any CSI-only rule scores exactly 0.5**.
- Training loss is weighted so that each g stratum of the *training partition* has equal weight. g is a function of the geometry inputs, so no label leaks.
- Raw balanced accuracy is also reported.

**Shortcut baselines** (`preflight/planted_control_check.json`)
- Cue-stop-only rule learned on the training folds: raw balanced accuracy 0.31–0.54 by fold (0.46 pooled); g-balanced 0.50.
- Geometry only: 0.50 exactly, since both pair members share stops, Tx and map.
- Oracle (cue stop + g): 1.00.

**Shortcut controls trained**
- **CSI-only** for all four architectures. This tests whether CSI implicitly encodes Tx direction.
- **Geometry-only** and **shuffled pose (shuffled geometry)** for D, the architecture of primary interest.

**Leakage**
- The cue rule uses the true labels only to generate the signal.
- Per-mission seeds and draws are independent of pair membership.
- Pairs never appear together in inference.

## 4. Controls and counterfactuals

**Matched shuffled CSI** for **each** architecture (natural, clean):
- CSI comes from an occupancy-matched donor in another cluster of the same partition.
- Donors are saved. The preflight found 0 partition or cluster violations.

**Counterfactual swap** for every run and fold: a test-pair member's own context is fed its partner's CSI. Reported:
- the mean |change|;
- the flip rate;
- the fraction moving toward the partner's prediction.

Within E1 pairs the contexts are identical, so the swap measures CSI sensitivity.

## 5. Acceptance rules (frozen)

**Positive-control capability (per architecture)**
- g-balanced accuracy ≥ **0.80**;
- **and** an improvement over the same architecture's planted CSI-only control ≥ 0.20, with the 95% cluster-CI lower bound > 0.

D must additionally exceed its geometry-only and shuffled-pose planted controls by ≥ 0.20, with the CI lower bound > 0.

If an architecture fails, its natural result is **inconclusive regarding sensing limits**.

**Natural spatial information (per architecture)**
- balanced accuracy ≥ 0.60;
- **and** a gain over its **own** matched shuffled-CSI control ≥ 0.05;
- **and** the paired cluster-bootstrap CI lower bound > 0, after Holm correction across the 4 architectures (one-sided bootstrap p-values, family α = 0.05).

**Architecture contrasts** (B−A, D−C, C−A, D−B on natural clean balanced accuracy)
- a claim needs ≥ 0.05 with the Holm-corrected (4 contrasts) CI lower bound > 0;
- **and** the better architecture must itself meet the natural rule. A difference between two chance-level models is not a positive claim.

**General rules**
- Any CI half-width > 0.10 is **INCONCLUSIVE**.
- 95% intervals and unadjusted values are reported alongside the corrected ones.
- **Promising candidate** = meets the natural rule. It then gets seed 1, ESP32-impaired evaluation, and its impaired matched shuffled control.
- If the budget cannot finish these, the result is reported as **provisional**.

## 6. Run order and budget

**Order**
1. Planted: A, B, C, D.
2. Natural: A, B, C, D.
3. Shuffled: A, B, C, D.
4. Planted CSI-only: A, B, C, D.
5. D planted geometry-only, then D planted shuffled pose.
6. Promising candidates: seed 1, impaired, impaired-shuffled.
7. If none is promising and the budget remains: D natural CSI-only and D natural shuffled pose (descriptive).

**Estimate.** About 2 min per run (E1.5 timings), so steps 1–5 ≈ 37 min.

Anything not reached is marked **pending**. No control is dropped while its main run is reported as a claim.

## 7. Strata (exploratory; n and cluster CIs)
- S3DIS vs procedural; B vs L motion; Tx placement; wall material;
- end-stop spacing; person perpendicular distance; Tx distance;
- approach vs none;
- g stratum (planted).

---
## Amendment AM1-E20 (15 Dec 2026, 10:53, written before any planted-control result was computed)

**Observed facts behind the change**
- The per-sample cue loop made folds 4× slower (91 s). The cue is now vectorized and re-verified: 540/540 placements correct, empties untouched.
- Even after the fix, a planted fold takes about 31 s of training, so the full list (steps 1–5) would exceed the 45-min cap.
- Only a partial training curve of PGC_A fold 0 has been seen; no fold result has been computed.

**Rule change (order, not criteria)**
- **Step 4:** planted CSI-only controls run **only for architectures whose planted g-balanced accuracy is ≥ 0.80**. An architecture below 0.80 already fails the capability rule, so its shortcut control cannot change the verdict.
- **Step 5:** D's geometry-only and shuffled-pose planted controls run only if D passes 0.80. Otherwise they run for the best passing architecture.

All acceptance criteria are unchanged.

**GPU time lost to the two stopped launches:** 240 s + 90 s, both in the ledger.

---
## Amendment AM2-E20 (15 Dec 2026, 10:56, written before any natural-CSI result was computed)

**Observed timing.** About 37 s per fold, about 3.1 min per run. Steps 1–3 (12 runs) alone would reach the 2,550 s cap and leave no budget for the planted shortcut controls, so no capability claim could be completed.

**Rule change (order only; criteria unchanged)**
- **Matched shuffled-CSI controls** run only for architectures whose natural clean balanced accuracy is **≥ 0.60** (point estimate).
- **Why this is safe:** the natural rule requires accuracy ≥ 0.60 *and* a gain over the matched control. Below 0.60 the verdict is **NO SIGNAL whatever the control shows**, so the control cannot change it. A promising architecture still gets its own matched control.
- **Budget priority after steps 1–2:**
  1. planted CSI-only for each architecture ≥ 0.80 (AM1-E20);
  2. D (or the best passing architecture) planted geometry-only and shuffled pose;
  3. matched shuffled, seed 1 and impaired runs for natural candidates ≥ 0.60;
  4. then, if budget remains, the matched shuffled controls for the remaining architectures, in A, B, C, D order, reported descriptively.

**Execution.** The running process (steps 1–3) is stopped after step 2 (NAT_D) and relaunched with the step order above.
