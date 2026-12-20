# Transfer 28 methods and replay notes

## Operator view

Run `python slam/robot_rx_pygame.py --search-model t26` or press **F5**. Allow at least four seconds of listening at each of three separate stops. Drive between stops. The three-stop search waits for a qualifying hidden detection or alert. The original startup mode remains available with F4. Press T for the simulator's truth overlay.

* For a single hidden walker, T26 now chooses **one** continuous sector from its trained distribution. The sector has the same area budget as the adaptive T24 sector. Its origin is the last listening position. Circle 1 marks the main estimate. Circles 2 and 3 remain 2 m search alternatives and can lie outside the sector. They do not represent extra walkers.
* A standalone alert can produce one search sector without inventing a tracker ID. There is no sector when both the alert and the tracker are inactive. For multiple detections the existing tracker takes precedence over the single-walker model. Each reported track gets its own sector and a color-coded ID. The tracker partitions heatmap cells by the nearest estimated track for display, using unseen cells for hidden tracks. Dashed boundaries indicate a track or memory without fresh radio support. The compact marker around a visible track or a track without assigned mass is a display aid. Its size has no calibrated probability interpretation.
* A detection count can differ from the true person count. Editing the scene changes sensor observations, while the truth switch changes only presentation. The multi-person fixture tests display behavior and does not establish multi-person localization accuracy.

[Single-walker validation replay](t28_single.png) · [Two-track display fixture](two_tracks_fixture.png)

## Learned model and selection

The main network uses 45 robot-relative spatial channels, including the preceding Wi-Fi and map models' outputs, three registered scans and the resampled polar distribution. The T26 training posteriors come from Transfer 27's out-of-fold caches. Training used the 64 Transfer 23 development training buildings, with eight walks per building. Six output fields estimate endpoint probability, clearance, probabilities of errors under 2 m and 1 m, risk of exceeding 6 m and distance error. The endpoint training objective includes angular and radial coverage. The four checkpoints chosen by validation loss were at steps 150, 325, 150 and 425.

The decoder proposes candidate first locations from the learned fields and scores each with a continuous sector constrained to contain that point. It preserves alternatives 2 and 3. Validation selected equal weights for the T26 and new polar distributions. A separate three-seed refinement branch trained on the same 1,280 scan views as T24 with new 15 cm clearance labels. It can adjust the first estimate locally within that sector. The decoder uses fixed geometric containment and area constraints on learned scores. Hidden geometry never enters the model as an input. Clearance labels and evaluation use the simulator's floor and obstacle distance map. The simulator sets the synthetic noise scale using the background channel. No empty-room observation is provided to the estimator.

The 16 validation buildings gave 105 of 128 clear first points both before and after training. One invalid point was fixed and one valid point was lost. Errors above 6 m fell from 33 to 26 while median error increased from 2.85 to 2.87 m. The validation choices missed the validity goal. The fresh test evaluates the fixed choices regardless, as specified in the [plan](../../../slam_out/v6_next/transfer_28/PLAN.md).

## Test design

Each procedural building contributes eight never-seen walks and one fixed transmitter. The receiver travels two perpendicular 1 m legs. Three listens of 400 amplitude packets each end at indices 399, 1099 and 2024. The renderer uses the corrected schedule with a final one-packet segment. Each target is the walker at the end of the last listen in the last receiver frame. Building windows are balanced across 12, 12.5 and 13 m. The matched challenge puts paired walkers at least 90° apart from the final stop while both Tx and Rx ranges match within 0.5 m throughout the last 0.5 s.

The ordinary and matched sets are evaluated separately. Every walk counts, including cases where an operator alert would have been suppressed. The benchmark measures localization for a known occupied scene, independent of presence detection. A Wi-Fi swap exchanges full radio inputs within the same layout and leaves the scans, route and label fixed. Differences use 5,000 paired resamples of whole buildings. Confidence intervals describe building variation under this simulator. They do not capture uncertainty in channel physics.

Physical validity requires an in-window first estimate on free floor with more than 30 cm clearance. It does not certify a reachable robot path or a correct room. The clearance-score subgroup at 0.8 in the audit is exploratory and excludes no cases from the main results. A funnel hit uses the true endpoint, separately from the check that the first prediction lies inside its own sector.

## Reproduction

The bulky caches are under `D:/kiroshi_cache/v6_next/transfer_28`. Small artifacts are in [the result directory](../../../slam_out/v6_next/transfer_28/). Scripts use existing upstream checkpoints and caches. On the completed workspace use these checks from the repository root.

```powershell
python -B simulation/v6next/verify_dual.py
python -B simulation/v6next/verify_dual.py --ui
python -B simulation/v6next/replay_dual.py
python -B docs/reports/transfer_28_2026-12-19/audit.py
```

For reproduction in a clean copy with the original upstream inputs, preserve PLAN.md, generate fresh data with `t28_data.py`, and run the following in order under `simulation/v6next/`. Training and data generation can run concurrently. Several scripts intentionally refuse to overwrite existing artifacts.

```text
t28_fit.py
t28_policy.py
t28_labels.py
t28_micro.py
t28_final.py
t28_eval.py lock
t28_eval.py test
t28_eval.py matched
```

The lock covers the evaluation and training scripts, selected policies, learned weights and upstream locked files. The audit checks that lock, verifies disjoint seeds and map hashes, replays the T26 baseline, validates donor identity and timing, and recomputes point and funnel metrics from the saved predictions.
