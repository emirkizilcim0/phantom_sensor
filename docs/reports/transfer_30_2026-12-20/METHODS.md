# Transfer 30 methods

## Task and data

One hidden walker moves through a previously unseen simulated building. One fixed transmitter and one robot receiver supply three successive four-second windows of Wi-Fi amplitude at the ends of two perpendicular 1 m legs and their starting point. Each target is the walker at the last packet, in the final receiver frame. Final packet indices are 399, 1099 and 2024. Inference receives the robot's observations, relative poses and existing model predictions. The simulator uses the background to scale additive noise. No empty-room measurement or prior floor plan enters the estimator. Full geometry supplies supervision and scoring only.

Development uses 64 training and 16 validation buildings from Transfer 23. T29's building-held-out T24 clearance and T26 posterior predictions supply training examples. New ordinary and range-matched splits use separate seeds and map hashes. Every layout contains eight never-seen walks. Window widths are balanced across 12, 12.5 and 13 m. The challenge pairs walkers at least 90° apart as seen from the final stop, matching distances to both radios within 0.5 m throughout the last half second. The simulation checks trajectory collisions, visibility and timing. These are localization trials conditioned on one person being present.

## Selector

[WideSelector](../../../models/wide_selector.py) uses a shared neural encoder for the incumbent and alternatives. Each location receives local and pooled estimates, probability mass around the candidate at several distances, and relative geometry. Two heads predict per-location outcomes and how a switch compares with staying. Loss terms cover large errors, hits within 2 m, clear hits, clearance, hits within 1 m, expected distance, pairwise gains and losses, and whether an alternative is closer. Five initializations train for 500 steps each. Validation loss selects checkpoints.

The exact Pygame T26 sector is fixed, including the numerical margin for edge cases. All alternate points are 0.6 m grid centers inside it at least 2.4 m from the T24 first estimate. The incumbent remains available in every mission. Four of five models must predict a large-error risk reduction. The final decision weighs risk reduction, predicted improvement in distance, hits and clearance, and ensemble disagreement.

If the chosen center matches an existing alternate, the two slots swap. When a new point is within 1.8 m of a backup, the incumbent takes the nearer backup's slot. Otherwise both backups remain in place. All three centers remain distinct. Only point 1 is constrained to the sector. This procedure is independent of the hidden geometry.

## Development amendment and lock

The first validation selection rescued seven large errors in one layout, six at a blocked point. A pre-test [amendment](../../../slam_out/v6_next/transfer_30/DEVELOPMENT.md) enlarged policy selection to 80 development layouts by adding four selector-held-out folds. T29 upstream features were reused. Other folds' feature generators can have seen upstream examples from a given fold, so these are tuning results only. The selection score discounts the strongest contributing layout. One rule was picked per model before any fresh scoring. The resulting full rule switched 138 of 640 development walks, reducing large errors by 33 at a cost of two first hits, four three-region hits, four clear hits and four clearance successes. It did not pass all development goals. The 54 fresh buildings decide whether the effect transfers.

## Controls and audit

* A separate learned selector receives registered scans, scan-only clearance estimates and candidate geometry. The proposals and fixed sector themselves are radio-informed. The comparison isolates additional information conditional on those proposals. Its own validation rule can produce a different switching rate.
* A center-seeking comparator switches on exactly the same walks as the full model and takes the eligible distant point nearest the receiver. This tests how far a simple move inward can account for the result. It inherits the full model's decision of when to switch.
* A full radio swap exchanges the radio streams within each building before all models. An additional swap holds the original points and funnel constant and changes only the radio-derived features entering the selector. The conditional scan-only output must stay identical. The ordinary donor is six slots ahead cyclically. Matched donors are the opposite member of the pair.
* Indicators use strict thresholds below 1 or 2 m and above 6 m. Physical validity requires an in-window grid cell on free floor with more than 30 cm clearance. This does not guarantee a navigable route. Percentiles and confidence intervals use 5,000 paired resamples of buildings. All walks count. The single primary gate is in the [plan](../../../slam_out/v6_next/transfer_30/PLAN.md).
* The [audit](audit.py) independently verifies dataset identities, stored map hashes, timing, endpoint labels, incumbent and funnel parity, legal switches, three-point distinctness, clearance and scores. It uses true endpoints after scoring to count potential gains for a perfect selector. Those counts are diagnostics only.

## Reproduction

The [lock](../../../slam_out/v6_next/transfer_30/lock.json) covers the trained selectors, selected settings, scripts and inherited checks. Large caches are on D at `D:/kiroshi_cache/v6_next/transfer_30`. Use a clean copy with upstream artifacts, the plan and development amendment for regeneration. The scripts protect existing results from overwrite.

```powershell
python -B simulation/v6next/t30_data.py
python -B simulation/v6next/t30_fit.py
python -B simulation/v6next/t30_policy.py
python -B simulation/v6next/t30_cross.py
python -B simulation/v6next/t30_select.py
python -B simulation/v6next/t30_eval.py lock
python -B docs/reports/transfer_30_2026-12-20/controls.py
python -B docs/reports/transfer_30_2026-12-20/review.py dev
```

Before fresh scoring, save checksums for controls.py, review.py, REVIEW_PROTOCOL.md, geometry.pt and expanded.pt as an array of Path and Hash entries in review_lock.json and the SHA-256 digest of strict.py in edge.sha256 in the output directory. The existing run already has these files. Use the following wrapper for fresh scoring in a clean reproduction.

```powershell
python -B docs/reports/transfer_30_2026-12-20/strict.py val
python -B docs/reports/transfer_30_2026-12-20/strict.py test
python -B docs/reports/transfer_30_2026-12-20/strict.py matched
```

The [independent review protocol](REVIEW_PROTOCOL.md) adds matched-count comparators to the locked test. The first ordinary run stopped before scoring when an exact boundary candidate in the proposals-fixed swap passed a vectorized check but failed the Pygame scalar test. The [edge amendment](../../../slam_out/v6_next/transfer_30/EDGE.md) intersects both checks in every fresh run. Weights, thresholds, and sector geometry were unchanged. Validation parity passed. Development tuning and initial development diagnostics use the original membership predicate. The historical T26 study sector lacks the numerical guards used by the Pygame version, which is the baseline here.

On the completed workspace, recheck without training or rendering.

```powershell
python -B docs/reports/transfer_30_2026-12-20/strict.py val
python -B docs/reports/transfer_30_2026-12-20/audit.py
python -B docs/reports/transfer_30_2026-12-20/walks.py
python -B docs/reports/transfer_30_2026-12-20/plot.py
```
