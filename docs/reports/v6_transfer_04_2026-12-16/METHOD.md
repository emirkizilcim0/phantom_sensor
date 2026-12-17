# Transfer 04 · Method and reproduction

16 December 2026 • Simulation only

## Question

Given a robot's partial map and three suggested search centres, can Wi-Fi select the right one more often than the map alone? The placement and ranking experiments are separate. Reordering a fixed set of centres cannot improve the proportion of trials covered by at least one centre.

## Data and separation

| Partition | Rooms | Buildings | Sites | Trials per site |
|---|---:|---:|---:|---:|
| Ranker training | 41 | 37 | 1,220 | 16 |
| Checkpoint and weight selection | 6 | 6 | 183 | 12 |
| Fresh test | 28 | 28 | 869 | 8 |

We used the screened Transfer 03 training and validation rooms, then generated 44 development layouts from seed 39301 onward. The first 16 feasible layouts expanded training and the other 28 formed the new test. We checked rotated and mirrored building occupancy hashes against earlier development layouts, the previous tests, augmentation and other new layouts. Previously sealed rooms stayed outside the study. Every test building is new to the predictors, but all come from a known simulator family.

The unit of generalization is a building. Each route has five listening stops, including lateral movements, and 10 s of data per stop. Driving adds time. A single known transmitter and a single mobile receiver are used. The simulator uses its geometry to plan a feasible route and place a hidden person. At inference the models see online LiDAR observations, route and transmitter poses and, for the ranking experiment, impaired Wi-Fi. No layout ID, prior floor plan, list of possible target sites, true position, per-room calibration or empty-room observation goes into a prediction. The mission assumes exactly one occupant. Presence, autonomous route planning, multiple people and walking were outside the test.

All test sites must fit a 32 cm horizontal body envelope. Every 5.5 Hz scan is checked for visibility from the start of the route. There are two new draws per site for each of breathing, breathing with sway, a small lean, and stillness. Yaw and assumed 15–30 dB receiver SNR vary across observations. This is simulated ESP32-style noise. Its real SNR distribution remains unmeasured. H4-PO is the main body. B3 keeps its surface and moves the front torso patches in two groups. The older plate and absolute smoothness limitations still apply.

## Learning placement

The floor network received 1,513 training maps from 256 separate layouts. The original two-layer images and 42,004 site labels were reconstructed exactly, then simulator floor masks and approximate clearance labels were added for supervision. Two small convolutional models predict floor, standing clearance, and the chance that a location has clearance and covers a training site. The training clearance approximation uses a distance transform on cell centres. Scoring treats occupied cells as closed squares and independently checks 32 cm clearance.

The prior model learned to select distinct regions by predicting the remaining coverage after each choice. Its score is combined with the new joint score using a weight selected from seven validation settings. The selected value was 0.45. The earlier learned feedback selects the remaining centres. All proposed centres remain predictions, which may land on walls or outside the room. The retrospective floor audit cannot be used by the predictor.

## Learning which centre to try

1. Build a packet sequence with the same noise, common phase fluctuations, phase slope, gain variation, integer quantization and packet loss as the earlier simulation. The new optional I/Q output preserves the complex stream. Taking its magnitude reproduced the old amplitude exactly in the receiver check.
2. Within each single listen, align common packet phase to its own observed subcarrier profile. Remove common gain and phase drift, then describe temporal and subcarrier variation with generic spectral and time summaries. Both complex and amplitude streams contribute. The 68 descriptors per stop use no other room or empty measurement. No physical location solver or mathematical teacher supplies the prediction.
3. Pass those features through a shared learned encoder. Each of three candidate positions is scored in relation to the five stop poses and transmitter. Training batches contrast different positions in one room and one motion condition. Candidate hits within 2 m supervise ranking. A second task matches signals to training coordinates from the same group. The network never sees an index indicating the map's preferred candidate.
4. Train two seeds for each of natural and artificial data, and use validation to select checkpoints. Average model scores across seeds and symmetric coordinate frames. Tune the contribution to the learned map logits using the probability assigned to any correct candidate on covered validation examples. The experimental comparison always includes a nonzero contribution. The validation option can disable it.
5. Test the ranking with the three candidate centres held fixed. The shuffled control computes expected hits over assignments of the observed Wi-Fi within the same building and motion group. In the viewer, a single permutation illustrates the intervention. Additional controls simulate a missing body response and an alternative person at least 1 m away with the same motion and noise seed.

The positive control deliberately adds an artificial, location-dependent carrier modulation before the receiver. It is computed only for an isolated diagnostic network. A separate check compares two observations from the same room and motion that each have exactly one correct centre, with different centres correct for the two examples. We score whether the network assigns the observations correctly more often than after exchange. This is easier than a single independent decision. Pairwise comparisons reuse trials. Uncertainty is computed over buildings.

## Evaluation and limits

The first-choice success criterion is strict error below 2 m. Both transverse sides receive equal weight, then trials within each side receive equal weight. All misses count, including when all candidates are wrong. Conditional accuracy on covered sites is secondary. The three placement checks ask whether the centre is on floor, whether a 32 cm body envelope fits and whether that envelope would also stay hidden. The 84 centres are averaged equally. Confidence intervals use 4,000 paired building resamples. Per-motion and high-SNR analyses are exploratory.

[Protocol](../../../slam_out/v6_next/transfer_04/PROTOCOL.md) · [Detailed rules](../../../slam_out/v6_next/transfer_04/RANKING_RULES.md) · [CPU integrity checks](../../../slam_out/v6_next/transfer_04/preflight.json)

## Reproduction

Use the project's Python and simulation environment. The historical development caches for Transfer 02 are on D:. The T4 output directory contains its own meshes' source grids, extracted path arrays, manifest, derived observations, weights and decisions. For a rebuild use a separate copy or clean experiment output directory. Exclusive writes protect the original data.

- Run t4_rooms.py to plan and extract paths. t4_aug.py and t4_floor.py build the additional training labels and fit the two models. t4_check.py and t4_smoke.py exercise the receiver, partitioning and metric logic.
- t4_chain.py requires complete cache metadata. It runs t4_signal.py for training and validation, t4_rank.py for both rankers, and only then t4_signal.py for the unseen rooms. Each GPU run is timed. The existing path extractor uses the inherited T3 trace label in the isolated T4 ledger. The first watcher stopped while reading an incomplete heartbeat and was replaced with a check on completed files and the end of the ledger. Rendering continued.
- Run t4_evaluate.py, t4_verify.py, t4_predict.py and t4_explorer.py for scores, independent counts, CPU replay checks and the standalone viewer. These scripts are in [simulation/v6next](../../../simulation/v6next/).
- The standalone [RegionPicker](../../../simulation/v6next/t4_predict.py) accepts a binary 2 × 96 × 96 online map with occupied and free channels, five stop coordinates, the transmitter coordinates and complex CSI of shape 5 × 1,000 × 52. Metres are measured from the first stop with x forward and y left. The map origin is (−5.2, −7.2) and cells are 0.15 m. Use the proposals method for the map-only path. Experimental scores are uncalibrated logits. The historical live amplitude-only recorder cannot supply these I/Q inputs.

No production checkpoint or live configuration was replaced.
