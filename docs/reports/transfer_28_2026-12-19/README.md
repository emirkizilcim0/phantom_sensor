# Transfer 28 | One funnel per detected person

**Decision on 19 December 2026** — The Pygame change passed. The new localization network improved physical clearance and missed the full promotion criteria. F5 uses the T26 single-sector decoder with the existing T24 first point. The trained T28 checkpoints remain research artifacts.

[Single-person Pygame replay](t28_single.png) · [Two-track display test](two_tracks_fixture.png) · [Methods, controls and reproduction](METHODS.md)

Press F5 to select T26. Listen for four seconds at each of three stops, moving between them. The main estimate is 1. The other numbered circles are alternatives. One detected track gets one funnel. An active Wi-Fi-only alert can also supply one provisional search funnel. No ground-truth person count is used. Tests covered zero through four track outputs with truth on and off, switching modes and 24 numerical comparisons to the T26 single-funnel reference. The multi-track check used injected track reports. The held-out experiment below tests one hidden walker per mission.

## Completely unseen simulated buildings

We trained on 64 development buildings and selected settings on 16 validation buildings. The fresh sets contain 432 walks in 54 other procedural buildings. The audit verified disjoint seeds, building and window hashes against previous transfer manifests. No visible walker or body collision was found in these missions. All first estimates from T28 were inside their own single sector. The sector area never exceeded the original budget. Average areas were 31.9 m² and 34.8 m², respectively.

| Metric | Ordinary baseline | Ordinary T28 | Range-matched baseline | Range-matched T28 |
|---|---:|---:|---:|---:|
| Walks | 288 | 288 | 144 | 144 |
| First point on floor with >30 cm clearance | 79.9% | **87.5%** | 80.6% | **84.0%** |
| Walker inside the single funnel | 60.8% | 62.5% | 59.7% | 56.9% |
| First point within 1 m | 14.2% | 14.6% | 6.3% | 6.3% |
| First point within 2 m | 34.4% | 33.3% | 22.9% | 23.6% |
| First clear point and within 2 m | 27.8% | 28.1% | 19.4% | 20.1% |
| Any of three within 2 m | 64.9% | 64.2% | 52.8% | 52.8% |
| Any of three clear and within 2 m | 54.5% | 55.2% | 43.8% | 43.8% |
| Median error | 3.87 m | 3.50 m | 5.49 m | 5.52 m |
| P90 error | 8.48 m | 8.34 m | 8.34 m | 8.52 m |
| Error >6 m | 33.0% | 30.6% | 43.8% | 43.8% |

The baseline pairs T24 points with the optimized T26 single sector. For context, the original adaptive sector contained 51.0% and 43.1% of walkers. The previous two-sector union contained 70.8% and 70.1% at the same total area. Requiring one continuous sector trades away some coverage when multiple directions are plausible.

![Paired differences with building-level intervals](comparison.png)

## What changed

* **Clearance improved.** The network moved 36 ordinary and 18 matched first estimates. It fixed 22 and 5 invalid points respectively, losing zero previously valid points. The ordinary gain was 7.6 percentage points (95% interval +2.1 to +14.6). The matched gain was 3.5 points (0.0 to +8.3). Across both sets 22 first estimates still landed in blocked cells and 37 lacked the clearance margin. None landed outside the window.
* **Accuracy remains limited.** On ordinary walks, errors over 6 m dropped from 95 to 88. Median error changed by −0.37 m (interval −1.33 to +0.17). First hits within 2 m fell from 99 to 96 and three-choice hits fell from 187 to 185. Matched funnel hits dropped from 86 to 82. Those declines violate the prespecified rules even though the intervals include zero.
* **Wi-Fi helped under some conditions.** Compared with swapping radio features between ordinary walks in the same building, intact T28 gained 14.9 points in funnel coverage (interval +8.3 to +22.6) and 6.6 points in first hits within 2 m (+0.7 to +13.2). In the range-matched test the differences were +0.7 points (−4.9 to +6.3) and −4.9 points (−11.1 to 0). This is consistent with a useful range cue. It does not establish reliable direction sensing or an improvement over the previous intact model.
* **Clearance confidence cannot substitute for localization confidence.** Of 151 errors exceeding 6 m, 130 still landed on clear floor. Among 111 predictions with clearance score at least 0.8, 108 passed clearance but only 28 were both clear and within 2 m. This subgroup is exploratory.

## Next step

Keep the T26 single funnel fixed and test a constrained correction inside it. Train the correction to predict the joint event of clearance and a 2 m hit, using out-of-fold errors. Preserve the old point whenever the correction lacks evidence of a gain. Evaluate recall separately on matched distances. Use fresh buildings for that comparison.

[Plan](../../../slam_out/v6_next/transfer_28/PLAN.md) · [Locked inputs](../../../slam_out/v6_next/transfer_28/lock.json) · [Ordinary scores](../../../slam_out/v6_next/transfer_28/test_report.json) · [Matched scores](../../../slam_out/v6_next/transfer_28/matched_report.json) · [Audit](../../../slam_out/v6_next/transfer_28/checks.json)
