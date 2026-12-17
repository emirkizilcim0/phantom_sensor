# Transfer 08 phase 3: frozen rules (17 Dec 2026; written before any phase-3 computation)
**Data:** existing development renders only (phase 2: 163 walking missions in 16 buildings, Walk6_001–020) unless a branch passes. Fresh layouts `t6_walk.plan(i)` for i = 601–700 stay unopened. Before any of them is generated, they are split by index:

| partition | layouts |
|---|---|
| dev-extension | i = 601–630 |
| validation | i = 631–660 |
| untouched confirmation | i = 661–700 (the first 12 feasible after fingerprint checks) |

**Already known before freezing** (disclosed, from `learn_walk12.json`):
- A natural 63.6% (56.9–69.8);
- A planted (pre-noise 2%) 76.2% on all pairs, 61.4% on equidistant pairs;
- D natural 63.1%; D CSI-only 65.4%.

## Phase 0 (controls for A and B, same learner, folds and seeds as phase 2)
- **Controls:** geometry-only, shuffled CSI (within building), no-person, trajectory-nuisance, no-Tx (Tx inputs zeroed), shuffled poses and CSI-only (identical to natural for A and B, because all poses are s0; reported as such).
- **Paired building differences:** A − B, A − shuffled, A − nuisance, A − no-Tx, D CSI-only − D full.
- **Leak checks:**
  - pairs where BOTH missions have zero clean body effect in all three A listens (no ray reaches the body) must be at chance (45–55%, or CI containing 50%);
  - speed-matched (|Δ mean speed| < 0.1 m/s) and heading-matched (< 45°) subsets are reported.

### Walking-cue acceptance (design A, descriptor learner)
**PASSES only if all hold:**
- natural ≥ 60% with CI lower bound > 50%;
- A − shuffled and A − nuisance CIs exclude 0;
- no-person and geometry-only within 45–55%;
- zero-signal pairs at chance;
- planted control ≥ 80% on all pairs.

**A planted is already known at 76.2%, so the descriptor learner FAILS this rule.** The walking cue can still pass only through phase 2: a representation reaching planted ≥ 80% on all pairs AND every other criterion above, on the same development data with ≥ 3 seeds. That representation must be named before phase 3.

## Phase 1 (diagnostics; not acceptance)
- **Learned probes** (building-grouped 4-fold cross-validation, 3 seeds) from listen data to: distance from receiver; distance from Tx; along/perpendicular link coordinates; 8-sector angle; near/far; approach/recede; heading.
- **Lag analysis:** pair matching with targets = position 0, 0.5, 1, 2 and 4 s before the end; the mean over the last 4 s; and the mean over the whole 12 s.
- **Reporting:** gains are reported over the geometry-only probe, the shuffled-CSI probe and the nuisance probe.

## Phase 2 (representations; only if Phase 0 shows the natural cue beats the controls)
- **Representations:** A describe; B raw-amplitude CNN; C temporal-difference CNN; D multi-resolution temporal CNN; E per-subcarrier encoder; F subcarrier attention; G joint encoder; H early geometry conditioning.
- **Budget:** start with the smallest decisive subset (A, B, D, G at 4 s and 12 s); extend only if one beats A.
- **Training:** matched width (~20–40k parameters), ≥ 3 seeds.

## Phase 3 (localization on existing data; only if the walking cue passes)
- **Candidates:** from the causal scan at s0 (T4 Screen, the existing T6 search network).
- **Primary metric (single, chosen now):** first-region within 2 m, side-balanced, on these development missions, under 4-fold building cross-validation.
- **Win:** a Wi-Fi + map ranker beats both map-only (T4 order) and shuffled Wi-Fi by ≥ 5 points, with the paired building CI excluding 0.
- **Ablations:** candidate-count experiments (2/3/5/10 and a heatmap) are secondary.
- **Coverage:** candidate coverage is reported separately.
- **Fresh confirmation (Phase 4):** only after a development win, once, on the untouched partition.

## GPU
- **Cap:** 1,800 s. Ledger: `slam_out/v6_next/transfer_08_phase3/gpu.jsonl`.
- **Storage:** bulky outputs go to `D:/kiroshi_cache/v6_next/transfer_08_phase3`.

## Amendment P3-A1 (17 Dec, user plan of 17 Dec; written before the directional, matched-lag and ranking computations)
### Directional study (existing 163 walking missions, design A at s0, robot heading 0)
**Robot frame:** x = robot heading, y = left. The link runs from the receiver (s0) to the Tx.

**Binary targets** (samples within 0.30 m of a boundary are excluded, as declared now):

| target | positive class | boundary |
|---|---|---|
| A | left of the Tx–Rx link | signed perpendicular coordinate |
| B | left of the robot heading | — |
| C | ahead of the robot | — |
| G | near the robot | 3.5 m |
| H | near the Tx | 3.5 m |

**Other targets:** I quadrant; J 8-sector (no exclusion); D along-link, E signed perpendicular, F absolute perpendicular (regression); K angle (sin/cos head, circular error).

**Models** (MLP probes, 4-fold building CV with the same folds, 3 seeds, 4 training noise draws, 1 evaluation draw):
- random; majority (training folds); geometry-only (Tx); map-only (36-sector noisy static scan); CSI-only; CSI + Tx; CSI + map; full (CSI + Tx + map);
- shuffled CSI (within building) + Tx + map; shuffled Tx (within fold) + CSI + map; no-person CSI + Tx + map;
- planted-direction control: before noise, the clean amplitude is multiplied by 1 + 0.02·sin(2πft), f = 1.0 Hz if the target is left of the link, else 2.2 Hz.
- CSI + receiver pose equals CSI-only, because the pose is constant at s0 (stated).

**Metrics:**
- accuracy (natural distribution), balanced accuracy, macro F1, confusion matrices, per-class recall;
- per-building balanced accuracy where both classes exist; the subset where the map-only model is wrong;
- building bootstrap (5,000) of pooled balanced accuracy differences.

**Directional acceptance (per binary target; the primary target is A, left/right of the link):**
- full balanced accuracy ≥ 65%;
- full − max(geometry, map, map + Tx (= full without CSI), shuffled CSI, no-person) ≥ +5 points, with the paired CI excluding 0;
- the planted-direction control ≥ 80% balanced;
- no-person and shuffled CSI not above the best non-CSI model plus 2 points.

The other targets are secondary. Holm correction is applied across B, C, G and H for any secondary claim.

### Historical position, matched pairs
Pair matching on the SAME pairs for every target time: pairs eligible (targets ≥ 1 m apart) under all specs. Specs: now, 0.25/0.5/1/2/4 s earlier, means over the last 1/2/4/12 s. The original unrestricted results are kept as they were.

## Amendment P3-A2 (17 Dec, after phase 2; rules unchanged)
- **Named representation:** the raw-amplitude CNN with a 4 s window (`t8p3_phase2.Enc('raw')`, W = 400). It passed every walking-cue criterion on development data (`phase2_verdict.json`).
- **What is re-run with it on CPU** (the GPU budget of 1,800 s is exhausted): the frozen directional rule (primary target A, left/right of the link; secondary H, near the Tx) and the frozen regional primary rule (T4 three regions, first-region within 2 m, side-balanced, ≥ +5 points over the strongest control, CI > 0).
- **Training and controls:** the same folds and 3 seeds, end-to-end training with noise drawn on the fly, and the same controls (map/geometry only, shuffled CSI, no-person, planted where defined).
- **Peaks-10** is reported as secondary.

## Amendment P3-A3 (17 Dec, after the reviewer's note; written before these computations)
### 1. Correction
`t8p3_rawloc.py` evaluated H_near_tx with only map + Tx (CSI zeroed), shuffled CSI and no-person, and WAIVED the planted control for H. Its "passed" flag for H is therefore NOT a pass under P3-A1; it is provisional. `rawloc.json` is kept unchanged.

### 2. Full verification of H_near_tx (raw CNN 4 s; same folds and 3 seeds; `t8p3_htx.py verify`)
**Controls, with CSI zeroed unless stated:** geometry-only (Tx context), scan-only (map context), map + Tx, shuffled CSI, shuffled Tx (Tx context permuted across training/test missions), no-person, and planted-H.
- The planted-H control is keyed to the H label: before noise, 2% modulation at 1.0 Hz if the target is within 3.5 m of the Tx, else 2.2 Hz.

**PASS for H only if all hold:**
- full balanced ≥ 65%;
- full − max(geometry, scan, map + Tx, shuffled CSI, no-person) ≥ +5 points, with the paired building CI excluding 0;
- planted-H ≥ 80%;
- no-person and shuffled CSI ≤ best non-CSI + 2 points;
- Holm across the secondary binary targets B, C, G and H: B, C and G are run with the same raw CNN, full model and controls. The one-sided bootstrap p-value of full − best is computed for each, and H must survive Holm at family-wise α = 0.05.

### 3. Learned Tx-distance auxiliary supervision for regional ranking and heatmaps (`t8p3_htx.py aux`)
**Architecture:** the shared raw-CNN 4 s embedding feeds:
- the listwise candidate scorer, with the learned 'none' output;
- an auxiliary head trained from ground-truth labels only during training: near/far the Tx (3.5 m), 5 distance-to-Tx bins (< 2, 2–3, 3–4, 4–5, ≥ 5 m), or continuous distance regression.

At inference no distance formula is used. The auxiliary head shapes the shared embedding, and the scorer sees only learned features plus candidate geometry.

**Variants:** none, near, bins (PRE-REGISTERED PRIMARY), reg. The loss is ranking CE + 0.5 × auxiliary loss.

**Candidate sets:**
- T4 three regions: primary; first-region within 2 m, side-balanced.
- Dense 24 × 24 grid: the heatmap; reported metrics are first cell within 2 m, median argmax error, and probability mass within 2 m.

**Controls** for every variant on both sets: shuffled CSI. Map-only for T4-3 comes from rawloc and is rerun here for the dense grid.

**Primary rule (T4-3, bins variant):**
- bins − max(map-only, prior order, shuffled CSI, no-auxiliary full) ≥ +5 points, with the paired building CI excluding 0;
- the auxiliary must help: bins − no-auxiliary, CI > 0, is required for the auxiliary claim.

Fresh buildings stay unopened.

## Amendment P3-A4 (17 Dec): GPU extension authorised by the user ("switch to GPU")
- **Budget:** the original 1,800 s phase-3 GPU budget was exhausted. The user authorised GPU use for the auxiliary Tx-distance study, with a hard ledger cap of 4,500 s total (+2,700 s), metered under the tag "T8p3 aux Tx-distance study".
- **Devices:** the H verification continues on CPU, unchanged. No rule changes.
