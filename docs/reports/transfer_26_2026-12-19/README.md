# Transfer 26 — Two search sectors at fixed area
19 December 2026 · Simulation only · One never-seen walker

**Pass for funnel containment.** The split sectors covered 218/288 ordinary walks and 83/144 distance-matched walks in 54 new procedural buildings. Both beat the original funnel at identical geometric area per walk. The three recommended centers, their order, and therefore point errors all stayed fixed. Nothing was installed in Pygame.

![Original and split funnels with the true endpoints](examples.png)

Blue contains the original first recommendation. Green covers a separate possibility. Dashed amber marks the original single funnel. Stars mark the simulated walker at the last sample. The examples show the first shared success, a recovery in the second sector and a lost hit in different ordinary buildings. The true walls and walker are shown for the reader only.

## Design

The [pre-test plan](../../../slam_out/v6_next/transfer_26/PLAN.md) required at least five percentage points more ordinary containment than the T24 reference, a positive lower confidence bound, an improvement over a single optimized sector, unchanged three-region coverage and no matched regression. The settings and weights were [locked](../../../slam_out/v6_next/transfer_26/lock.json) before test scoring. Test renders were produced independently during development.

* T23 supplied 64 training and 16 validation buildings. Four neural networks learned the final position distribution in 72 angular bins and 14 radial bins from the existing three-listen Wi-Fi and causal scan pipeline. Convolutions wrap across the angle boundary. Training used endpoint probability, radial distribution and angular coverage losses. Model selection used validation only. The split sectors covered 93/128 validation walks versus 73/128 for the reference.
* The decoder scores sectors by learned probability mass. On every walk the area budget equals the existing adaptive sector computed from T19 heat and the T24 first center. Candidate widths span 30° to 150° in 15° steps with 5° angular sampling. The primary receives 30% to 80% of the budget in 10-point steps and contains the first recommendation. The second receives the rest, with a minimum 10° gap. Search sectors are display geometry. Neither a prior map nor an empty-room reference enters inference.
* The optimized single sector uses the same posterior, first-center constraint and full budget. The full ring uses that posterior to choose radial limits at equal area. The radio control swaps all three listens within each building, between matched partners on the challenge. The area distribution stays the same within each building for that control.
* Each building supplies eight walks with a single transmitter, one mobile receiver and three four-second listens on a right-angle route. T22 packet timing is preserved. Audit checks covered final packet and position alignment, visibility, collisions, manifest separation and both center and area preservation. The matched pairs end at least 90° apart with both receiver and transmitter range gaps within 0.5 m over the final half second. Simulated windows measure 12, 12.5 or 13 m across. All data come from the same generator family with existing walker range limits.

## Results

Containment means the continuous final walker position falls inside the displayed sector union. All walks count independently of presence alerts. Area includes parts extending through walls or beyond the simulated window.

| Method | Ordinary, 36 buildings | Matched, 18 buildings |
|---|---:|---:|
| Existing adaptive sector |159/288 · 55.2%|56/144 · 38.9%|
| Full ring |101/288 · 35.1%|61/144 · 42.4%|
| Optimized single sector |190/288 · 66.0%|77/144 · 53.5%|
| Split with swapped Wi-Fi |177/288 · 61.5%|81/144 · 56.3%|
| **Split with correct Wi-Fi** |**218/288 · 75.7%**|**83/144 · 57.6%**|
| First and second sector hits |143 + 75|57 + 26|
| Original and split mean area |32.31 m² each|33.32 m² each|
| First and second mean area |19.90 + 12.41 m²|21.18 + 12.15 m²|

Paired gains in percentage points, with marginal 95% intervals from 5,000 whole-building bootstrap resamples.

| Split minus comparator | Ordinary | Matched |
|---|---:|---:|
| Existing adaptive sector |+20.5 [12.8, 28.5]|+18.8 [7.6, 29.9]|
| Optimized single sector |+9.7 [2.4, 17.4]|+4.2 [−2.8, 10.4]|
| Split with swapped Wi-Fi |+14.2 [9.7, 19.1]|+1.4 [−3.5, 5.6]|

On ordinary walks, splitting helps beyond improving the single-sector prediction. On matched walks the original reference is beaten, but the independent benefit of splitting is uncertain. The swap control supports a contribution from Wi-Fi in ordinary buildings. It cannot establish reliable directional discrimination between range-matched partners.

| Window | Ordinary original → split, out of 96 | Matched original → split, out of 48 |
|---|---:|---:|
| 12 m |68 → 80|20 → 24|
| 12.5 m |44 → 68|18 → 23|
| 13 m |47 → 70|18 → 36|

## What changed for the robot

* Ordinary containment improved in 26 buildings, tied in five and worsened in five. The split recovered 78 walks and lost 19. Matched containment improved in 12, tied in four and worsened in two, recovering 35 and losing eight.
* Of 83 ordinary first-choice errors over 6 m, the split contained 54 walkers versus one with the reference. Of 67 matched large errors, the split contained 25 versus one. The first-center median errors remain 3.18 m and 5.56 m. Any of three centers within 2 m remains 59.0% and 45.1%.
* The split still missed 70 ordinary walkers and 61 matched walkers. Of these, 37 and 33 respectively fell outside both angular spans. The remaining 33 and 28 fell inside a span but outside its radial limits.
* This experiment did not score end-to-end detection, motionless people, multiple people, real buildings or hardware. Geometric area does not measure navigation time. The next step is an optional two-sector Pygame overlay with both alternatives visible, followed by a replay that includes alert timing, missing listens and tracker overrides before considering a default change.

## Reproduction

[Model](../../../models/split_funnel.py) · [Decoder](../../../simulation/v6next/t26_sectors.py) · [Ordinary results](../../../slam_out/v6_next/transfer_26/test_report.json) · [Matched results](../../../slam_out/v6_next/transfer_26/matched_report.json) · [Independent checks](../../../slam_out/v6_next/transfer_26/checks.json)

From a fresh output directory with the earlier model dependencies and caches available, use the scripts in simulation/v6next in order of dependency. t26_data.py generates test traces on D:/kiroshi_cache/v6_next/transfer_26, t26_fit.py trains on existing development data, t26_sectors.py runs synthetic geometry checks, then t26_eval.py takes lock, test and matched as separate arguments. Existing weights and scores have overwrite guards.

To recheck saved predictions from the project root, run the following.

```powershell
python -B docs/reports/transfer_26_2026-12-19/audit.py
python -B docs/reports/transfer_26_2026-12-19/plot.py
```
