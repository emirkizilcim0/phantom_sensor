# Interpretation notes for the final report

15 December 2026 · Evidence through E2-0 · [Results](README.md) · [Original reports](CATALOGUE.md)

## Keep the comparisons separate

- **Task.** Old tracking studies grouped long-hidden people with never-seen people. E1 required continuous occlusion. The [historical baseline](../pre_e1_2026-12-14/README.md) explains the distinction between per-scan tracking and per-mission presence.
- **Spatial target.** The 252 mirrored pairs vary along the route. None switches sides across the route. Of these pairs, 200 omitted the approach leg. The [perpendicular study](sources/v6/e1_perp/design.md) is a design document.
- **Data reuse.** E1.5 and E2-0 revisited E1 development missions. The findings are exploratory. Keep future confirmation buildings independent of decisions about simulator settings, architecture and thresholds.
- **Body model.** The corrected wall geometry improved numerical observability. A different signal at two positions in one room does not establish that the network can locate people in a new building.
- **Architecture.** E1.5 and E2-0 used different synthetic cues. Their scores cannot be interpreted as a trend. B's result supports early geometry conditioning for the specific interaction tested. The natural result applies to this setup and cannot establish physical impossibility.

## Review corrections and unresolved items at the cutoff

| Issue | Evidence and reporting guidance |
| --- | --- |
| Transmitter imbalance | The transmitter was closer to the final stop in 116 of 252 pairs. Averaging the two direction strata gives 50% for the cue-stop-only rule. The trained CSI-only control scored 51.71%. [Control results](sources/v6/e2_0/E2_0_RESULTS.json) |
| Statistical comparisons | Only A received a natural shuffled control under the budget amendments. B, C and D missed the absolute accuracy requirement. Do not report a measured gain against their own shuffled controls. Preserve four hypotheses in any corrected multiple-comparison analysis. [Design and amendments](sources/v6/e2_0/E2_0_DESIGN_FROZEN.md) |
| Scope of the CPU study | The six additional representations were tested with linear probes. A null probe result leaves nonlinear representations open. [Probe results](sources/v6/e2_0/cpu_representations.json) |
| Real recording quality | At E2-0 closeout, the synthetic recording test did not establish that missing LiDAR or target coordinates would fail quality control. Check valid scan coverage, session events, within-window CSI samples and consistent coordinate frames before accepting real trials. |
| Trial plan | Verify that the 36 full-study empty trials cover all four route and transmitter combinations equally. Keep the real-world protocol separate from results until observations are collected. |
| Future weights | B3c requires a reproducible retrain with checkpoint saving before hardware evaluation. [Baseline and reproduction details](sources/v6/e2_0/E1_5_PRESENCE_BASELINE.md) |

## How to use the data

The [comparison table](comparison.csv) stores fractions on a 0–1 scale and errors in metres. Filter by task before comparing models. The source column gives paths relative to this folder. The [checkpoint index](checkpoint_index.csv) uses paths relative to the project root. Blank match fields indicate experimental weights absent from the pre-E1 installation.

The source copies retain the wording and caveats of the original authors. Some reference scripts, logs or model files in the working project. Use the [source inventory](sources.json) to locate those original directories. For the next report, distinguish performance on new positions in familiar rooms from results on wholly unseen buildings.
