# Transfer 12 · How the comparison works

## Listening schedule

| Time in simulation | Motion | Input |
|---|---|---|
| 0–4 s | Stopped at A | 400 amplitude packets and a noisy scan |
| 4–7 s | Drive 1 m, settle 0.5 s | No radio |
| 7–11 s | Stopped at B | 400 amplitude packets and a noisy scan |
| 11–16.25 s | Turn 90°, drive 1 m, settle 0.5 s | No radio |
| 16.25–20.25 s | Stopped at C | 400 amplitude packets and a noisy scan |

The robot uses the Pygame speeds of 0.4 m/s and 40°/s. One transmitter is fixed for the entire mission. Walks run continuously through the drive and turn at 0.55–0.90 m/s. The route is scripted using simulator geometry during scenario generation. This experiment assumes accurately registered poses. It does not test learned route selection or SLAM drift.

The stationary control observes the same walking person from C at the same times. All methods share the last stop including its amplitude noise draw, scan, clock and target. Earlier receiver positions change both the radio link and scan. The within-building shuffle preserves all poses, scans and the final observation while substituting a different walk's two earlier radio observations. Its result averages all seven other walks. This control isolates the usefulness of matching earlier radio to the current walk.

## Models and controls

Transfer 10 supplies a per-stop scan distribution, standing score and gated radio evidence. Transfer 12 carries a learned spatial state between stops. Each update shifts this state by the receiver translation in common map coordinates. Convolutions propagate spatial evidence, and the network learns how much history to keep using the current evidence, movement and elapsed time. Training uses a spatial loss at each endpoint and an auxiliary loss for displacement between endpoints. The same three-region decoder and clearance settings serve all methods. The learning target is where the walker is at the end of the listen.

The scan-only control removes the radio adjustment. The Transfer 10 baseline sees the final observation only. The Transfer 12 last-only control uses identical weights to the mobile model with an empty state. The two-stop control starts at B. The network learns from both moving and stationary training sequences, with two receiver-noise realizations. Each of three seeds is selected using the final validation position loss. No test outcomes determine checkpoints.

## Data and claims

All splits use new procedurally generated simulated buildings with disjoint seeds and rotation/reflection occupancy hashes checked against the T9–T11 manifests. The generator requires tenable routes and enough floor hidden along the entire route. It constrains the walker to remain in that common hidden region. Walkers can turn back. Consequently, this benchmark does not represent all trajectories in arbitrary buildings. Movement effects refer specifically to these L-shaped routes and walks.

Each split has eight walks per building. Test uncertainty is based on 10,000 paired bootstrap draws of complete buildings. Within 2 m means a search centre is less than 2 m from the walker. First and any hit rates balance the signs of the lateral coordinate in map axes. Median and P90 use unweighted distances. A centre is classed as clear if the simulator floor raster has more than 0.30 m clearance, which does not imply reachability. The simulation retains the original simplified body and receiver noise assumptions. No empty measurement, target or hidden map is supplied at inference. Empty amplitude sets only the simulator's noise scale. All missions have a walker. No presence, empty-room accuracy or hardware claims follow from this study.

## Files and replay

- The research code is under `simulation/v6next`. The scripts `t12_data.py`, `t12_audit.py`, `t12_train.py`, and `t12_eval.py` implement the locked experiment. `t12_checks.py` checks causality and pose alignment. `report_transfer12.py` verifies and exports the saved predictions.
- `models/mobile_search.py` contains the network. `models/mobile_locator.py` provides CPU inference without simulation caches. Create one MobileLocator with a fixed transmitter position in metres. Pass each completed listen to listen(end_seconds, robot, scan, amplitudes) with a 2 × 96 × 96 robot-centred scan aligned to map axes and 400 × 52 amplitudes. The returned regions are in map coordinates. Reset when starting a new search or changing coordinate frames. This is a research adapter for the later UI.
- Checkpoints are in `slam_out/v6_next/transfer_12`, using the Transfer 11 encoder and decoder. The [backup](weights.zip) contains all three weight files and the experiment lock. Bulk simulation caches are under `D:/kiroshi_cache/v6_next/transfer_12`. Keep these layouts out of future confirmation sets.
- With the caches present, run `python -B simulation/v6next/check_mobile_locator.py test` to check one streaming timeline per test building against stored offline predictions. The replay changes the origin of the map and uses no target to make its predictions.
