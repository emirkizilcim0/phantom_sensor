# Pygame comparison and implementation

From the project root, choose one of these commands. Both experimental modes use the regular simulator, the multi-person tracker and its original presence and localization networks.

| Mode | Command |
|---|---|
| Unchanged default | `python slam/robot_rx_pygame.py` |
| Transfer 10 with the existing activity detector | `python slam/robot_rx_pygame.py --search-model t10` |
| Experimental temporal search | `python slam/robot_rx_pygame.py --search-model temporal` |

Use the same `--seed`, area, window, transmitter, and robot stop for comparisons. The search assistant assumes one hidden walker. The default scene starts with one person. Use **T** to hide or reveal truth and **M** for details. Drive with WASD and release the keys to listen. Wait for the simulated clock to advance eight seconds after streaming begins. Ray tracing may take longer than wall-clock time. If no additional walking alert is raised, the tracker can still operate independently.

### Reading the display

- Temporal 1/3, 2/3 and 3/3 show how many four-second windows are available. Consecutive windows overlap by two seconds. Predictions update every half-second and reuse at most eight seconds of history from the same stop.
- Wi-Fi weight is the Transfer 10 gate for the most recent window. It is not a probability of a correct location. The three numbered circles describe possible locations of one person.
- The temporal GRU shares state between a walking-activity output and a spatial correction. The correction modifies the learned heatmap before the standing-clearance and large-error decoder picks three regions. The amber sector uses the same heatmap and first choice with the existing display function. There is no independently trained funnel head.
- The multi-person tracker still owns the track count, identifiers, visible observations and recently seen memory. If a single hidden track survives, it takes the first slot. In that case the remaining circles are alternatives. A standalone alert does not create a tracked person.
- The interference veto can suppress the extra search and clear its history. Any drive or stop boundary resets the rolling model. Neither additional mode is combined with the classic-only or T5 switches.

![Headless Pygame replay in temporal mode](temporal/pygame.png)

The screenshot uses a previously recorded training walk for a software check. It is not evidence about unseen-room performance.

### Reproducibility

The runtime reads the exported CPU encoder, frozen decoder and optional temporal ensemble from `slam_out/v6_next/transfer_11`. It does not import the research simulator or need the D-drive data. The regular tracker and walking-assistant checkpoints are still required. The experiment data live in `D:/kiroshi_cache/v6_next/transfer_11`.

The research scripts are under `simulation/v6next`. The generator reuses the T9 layout planner and creates new eight-second walks. The unmodified Pygame worker supplies clean amplitudes in an isolated process. Independent noise draws use the same simulator convention as T10. The background signal supplies the simulation noise scale and empty controls only. Training uses 24 layouts, two noise draws and three seeds. Eight other layouts select checkpoints and thresholds. At 4, 6 and 8 s the temporal threshold targets an upper 5% tail in validation empties. The T10 baseline keeps the existing Wi-Fi-only alert at 0.5. The separate matched comparison uses a common validation target.

- `t11_data.py` manages training, validation and locked test renders.
- `t11_train.py` exports the frozen CPU model and trains temporal weights.
- `t11_eval.py` scores the locked checkpoints. The test uses 5,000 paired building resamples.
- `verify_temporal.py t10` and `verify_temporal.py temporal` perform headless Pygame replays. `verify_temporal.py audit` checks geometry.
- `report_temporal.py` checks saved outputs and regenerates tables without fitting models.

Preserve the run and choose different layouts for any future confirmation.
