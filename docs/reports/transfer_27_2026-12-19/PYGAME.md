# Using the Transfer 26 dual funnel

From the repository root run

```powershell
python slam/robot_rx_pygame.py --search-model t26
```

Or start normally and select **T26** or press **F5**. F4 returns to Original. F1–F3 select T10–T12. The original selection is still the default. T26 uses the multi tracker and walking assistant. The classic and T5 options have different interfaces.

## Seeing the prediction

1. Use one walking person behind a wall. Select **Stops** to see listening positions and **Truth** to show the simulator-only person marker. When editing a person use the **Walk** behavior.
2. Stop until the panel shows a completed listen, at least four simulated seconds. Drive about a meter, stop again, then turn and drive about another meter before the third listen. Stay within 20 simulated seconds between consecutive listen end times. The research route is an L, but the UI permits free driving.
3. A refresh while stationary replaces that stop's window. It does not create a new stop. You can select T26 after listening because the comparison modes share the recorded inputs. Clear stops after changing the environment. Editing people clears history automatically.
4. On an eligible alert, **blue A** contains the first recommendation and **green B** is another possible location for the same walker. The panel gives angular widths and near/far distances. The three numbered circles have 2 m radii. The search order lists the distances to their centers. The purple heatmap shows the T26 posterior. The Wi-Fi weight is the existing radio gate for the last observation. It is not a probability of containment.
5. The model-only row is conditional on occupancy. It can give a distance even when the search overlay is suppressed. A current visible track, recent visual memory, multiple tracks, interference, insufficient history or no alert can suppress the dual search. Before it is active the ordinary tracker can still draw its own sector. T26 keeps its three standalone centers instead of substituting a tracked point. Underlying tracker state and other modes remain available.

![Validation replay with hidden walker and both sectors](t26_replay.png)

This screenshot uses recorded T23 validation walk W9_22007, first walker. The offline replay supplies three saved radio windows and stop poses and replays noisy scans at each stop. It uses the first eligible alert among the validation rooms tried. The displayed walker is simulated ground truth. This is an interface demonstration, not a navigation test.

## Checks and limitations

* [verify_dual.py](../../../simulation/v6next/verify_dual.py) replays 24 validation walks with the same amplitude inputs, poses and scans as the offline pipeline. All centers and sectors matched within numerical tolerance. The model uses only observation history and known transmitter offsets. The adapter loads trained CPU networks once when needed. Refreshing a full comparison took about 0.2 seconds during the concurrent render on this computer.
* Run the same script with `--ui` to exercise the headless Pygame fixture, button switching, rotation, scene clearing and motion reset. Its synthetic history is solely for testing UI state. [replay_dual.py](../../../simulation/v6next/replay_dual.py) creates the separate validation screenshot above.
* The integration leaves the existing simulator radio clock and presence logic in place. Interactive mode uses the live worker's 50-packet segments, estimated poses and variable paths. Offline benchmarks use corrected final-packet timing and recorded poses. A full live navigation accuracy benchmark remains open. The T27 priority experiment did not replace these controls.
