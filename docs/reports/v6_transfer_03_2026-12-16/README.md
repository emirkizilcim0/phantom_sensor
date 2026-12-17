# V6 • Learning where to search in a new building

16 December 2026 · Simulation study · Transfer 03

[Explore every trial in the offline replay](replay.html) · [Experiment files](../../../slam_out/v6_next/transfer_03/) · [CPU predictor](../../../simulation/v6next/t3_infer.py)

**Recommendation.** Use the learned map model to suggest three areas to search after a separate presence decision. Keep the radio correction experimental. On 14 unseen procedural buildings the first location was within 2 m in 38.7% of trials. Allowing all three suggestions raised coverage to 75.2%. On 40 other unseen buildings those rates were 35.3% and 68.5%. Moving the hidden person within a room leaves the map-only output unchanged. This model learned where a never-seen person is likely to be given the robot's observations. The study did not establish person-specific tracking from Wi-Fi.

## Primary comparison

The models received the same 429 hidden sites, with eight simulated observations per site, for 3,432 trials in 14 new procedural buildings. Each site had two draws per motion condition. Results weight each transverse side equally, then each trial equally within that side. The first proposal is the model's answer. Three-area coverage measures whether **any** of three proposed points is less than 2 m from the true site. Only an evaluator with ground truth can select the closest point.

| System | Median error | P90 error | Within 1 m | Within 2 m | Over 5 m | Correct side | Three-area coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| Transfer 02 DIV5 with Wi-Fi | 3.58 m | 6.31 m | 9.0% | 21.2% | 24.7% | 72.4% | 26.0% |
| Transfer 02 DIV5 without Wi-Fi | 3.81 m | 6.35 m | 3.7% | 16.4% | 27.9% | 75.7% | 18.5% |
| **Transfer 03 map** | **2.48 m** | 6.62 m | **12.1%** | **38.7%** | 27.1% | 76.3% | **75.2%** |
| Transfer 03 with Wi-Fi | 2.48 m | 6.61 m | 12.0% | 38.7% | 27.0% | 76.4% | 75.5% |
| Same with shuffled Wi-Fi | 2.48 m | 6.62 m | 12.1% | 38.8% | 27.0% | 76.4% | 75.5% |
| Same with no simulated body response | 2.48 m | 6.61 m | 12.1% | 38.7% | 27.0% | 76.4% | 75.5% |
| Same with B3 respiration | 2.48 m | 6.61 m | 12.0% | 38.7% | 27.0% | 76.4% | 75.5% |

The registered primary endpoint passed. Compared with Transfer 02 with Wi-Fi, Transfer 03 with Wi-Fi gained **49.5 percentage points** in three-area coverage, with a paired 95% interval of **38.1 to 60.7 points**. The single guess gained 17.5 points within 2 m, interval 10.1 to 25.8 points. The 1.10 m median reduction had an interval of −0.06 to +1.51 m, so its size is uncertain. P90 error and the frequency of large misses increased. In proct3_16 every first guess was over 5 m away. The unweighted first and three-area rates with Wi-Fi were 38.7% and 74.4%.

**Radio contribution.** Against the new map model, adding Wi-Fi changed coverage by +0.27 points, interval −0.13 to +0.93. In a paired swap using another site at least 1 m away with the same motion, orientation and receiver noise draw, the first guess changed in 0.79% of trials and moved toward the donor in 0.55% overall. Ties are counted as no improvement. The 60% swap criterion and the 0.30 m median criterion were missed. First-guess success with Wi-Fi was about 39% for all four conditions. The conclusion applies to breathing, sway, a small lean and stillness. No person walked between sites in this experiment. These controls do not prove that all CSI localization is impossible.

## Independent follow-up on large misses

After inspecting the primary results, I specified a separate comparison on **40 further procedural buildings and 1,221 hidden sites**. This evaluated the map path only. The two Transfer 03 variants made a single set of predictions per route. The second variant used a new first-choice model trained with an additional penalty for errors over 5 m. The original models and scores remain unchanged.

| System | Median | P90 | Within 2 m | Over 5 m | Three-area coverage |
|---|---:|---:|---:|---:|---:|
| Transfer 02 without Wi-Fi | 4.05 m | 6.97 m | 16.3% | 36.2% | 19.0% |
| **Transfer 03 map** | **3.00 m** | 7.04 m | **35.3%** | 33.2% | **68.5%** |
| Cautious first guess | 3.02 m | 6.44 m | 32.3% | **29.0%** | 66.3% |

The map model's first-guess improvement was +19.1 points, interval +11.3 to +27.1. Three-area coverage increased by 49.5 points, interval +40.6 to +58.3. The cautious model reduced large errors by 4.25 points relative to the Transfer 03 map model, interval 1.48 to 7.37. It also lost 3.07 points of first-guess success. The follow-up rule allowed a maximum loss of 3.00 points, so retain the original map model. Both studies used 4,000 paired whole-building bootstrap resamples. The repeated observations are correlated within buildings. The two tests used different baselines and should be presented separately.

## What changed

- **Audit of Claude's run.** Recomputed the original DIV5 and DIV5cf scores from predictions. On the original test set, DIV5 with Wi-Fi had 4.15 m median error against 4.06 m without. The stronger artificial cue was learnable, but the Wi-Fi-first model reached 5.23 m on natural signals. The previous and new test sets differ. Use the paired table above for comparisons.
- **Geometry.** I repeated DIV5 visibility at every scheduled 5.5 Hz scan. No legacy site was visible with the 32 cm envelope. A stricter floor clearance check excluded 63 training, six validation and 13 historical test sites. These are possible intersections, not confirmed mesh collisions. The new radio training used 717 sites across 25 rooms and validation used 183 across six. Prior checkpoints were left unchanged.
- **Map training.** Added 1,513 views and 42,004 hidden training coordinates from 256 independent layouts. This augmentation used nine simplified LiDAR observations per view. Scoring always used full scheduled scans. A convolutional network learned coverage from ground-truth training coordinates. It scores a 24 × 24 grid at 0.6 m spacing, then uses a learned response to previous choices to cover additional likely sites. The CPU implementation averages two seeds and mirrored views. No full layout, reference measurement, candidate list, target coordinates or room ID is supplied during prediction.
- **Wi-Fi.** The experiment uses one known transmitter and one receiver on a robot. Five non-collinear stops contribute 10 s each. The receiver model generates impaired amplitude CSI with the historical normalization. A compact network combines temporal and subcarrier statistics with the geometry of each stop. It learns to distinguish sites inside the same room and motion condition. Both seeds selected step 300 by validation contrast loss. Validation selected a correction weight of 0.25 by binary cross-entropy. Shuffling permutes observations within room and motion. Removed-body and donor variants share the original impairments. None is needed by the predictor at inference.
- **Body.** Claude's B2 lost only about 1.55 dB in the 0.5 m broadside test. B3 retains the neutral H4-PO surface and separates 520 chest and 390 abdominal patches from 6,821 rigid patches. It models a smaller delayed abdominal movement during breathing. Neutral surface error was below 4 × 10⁻¹⁶ in the CPU check. Broadside attenuation was 10.07 dB at 0.5 m and 13.93 dB at 1.5 m. The relative B2 checks passed, including 0.017 dB mesh drift. The original absolute G1 and G4 concerns remain. B3 is an exploratory sensitivity check on the same fitted models. The primary comparison used the historical body.
- **Data separation.** The two new sets use fresh procedural seeds beginning at 38501 and 38541. All 310 augmented and test layouts had distinct occupancy hashes including rotations and mirrors. I compared the fresh sets with development-only procedural grids. I did not open the sealed rooms. The older Transfer 02 duplicate checker globbed all Proc_*.npz grids for hashing, a pattern that includes reserved names. I found no evidence of training or evaluation on those reserved rooms.
- **Verification.** An independent CPU replay of all 14 primary map predictions agreed exactly with the GPU coordinates. Separate counts verified the key coverage metrics for all eight variants. The first evaluation attempt stopped before inference due to missing DIV5 metadata. After that metadata fix it ran with unchanged weights. The local GPU ledger charged 409.1 s including extraction, fitting, the failed start and evaluation.

## Limits and use in the capstone

All missions assume one occupied site. The evaluation cannot measure presence, empty-room false alarms or live tracking. Receiver SNR of 15–30 dB is assumed. These are unseen buildings from a shared procedural generator. Generalization to real buildings or other simulators remains unknown. Geometry was used offline to construct feasible routes and hidden labels. No autonomous route policy was evaluated.

An additional simulator-only floor audit found that 85.1%, 51.0% and 51.0% of the map model's first, second and third centres fell on floor in the primary study. In the follow-up these fractions were 86.1%, 70.5% and 61.6%. A circle can overlap a plausible location even if its centre is in a wall or beyond the room. Treat outputs as regions to investigate. They are unsuitable as driving waypoints. The next experiment should compare models on fresh buildings using both floor validity and held-out Wi-Fi discrimination between candidates. Keep the simulator's floor labels out of the predictor.

## Reproduction and artifacts

- [Registered protocol](../../../slam_out/v6_next/transfer_03/PROTOCOL.md) and [follow-up rule](../../../slam_out/v6_next/transfer_03/FOLLOWUP.md)
- [Primary scores](../../../slam_out/v6_next/transfer_03/scores.json), [replication](../../../slam_out/v6_next/transfer_03/replication/scores.json), [body](../../../slam_out/v6_next/transfer_03/body.json), [floor audit](../../../slam_out/v6_next/transfer_03/floor_audit.json) and [verification](../../../slam_out/v6_next/transfer_03/verification.json)
- [Search training](../../../simulation/v6next/t3_search.py), [radio model](../../../simulation/v6next/t3_radio.py), [B3 simulation](../../../simulation/v6next/t3_data.py) and [CPU inference](../../../simulation/v6next/t3_infer.py)

From the project root, run the following in the project's Python environment to recover the map suggestions from a saved online scan. The output is three rows of x and y metres relative to stop 1. Positive x is forward along the route and positive y is left. The two-layer input holds occupied and free cells. The caller supplies the measured x coordinate of the middle stop.

```python
import sys
import numpy as np
sys.path.insert(0, "simulation/v6next")
from t3_infer import Searcher
from t3_search import OUT, read

name, example = next(iter(read(OUT / "new.json").items()))
online = np.load(OUT / "buildings" / f"maps_{name}.npz")["DIV5"][-1, :2]
print(Searcher()(online, example["stops"]["c"][0]))
```

The trained weights are search_325.pt and search_832.pt in the experiment directory. Checkpoints with the radio and risk prefixes are experimental. To rebuild on this machine use a fresh experiment output directory and the existing Transfer 02 caches on D:. The scripts in simulation/v6next have the t3_ prefix. Run audit, rooms, trace, augment, body, search, radio, test, score, more, risk, repeat, verify, floor and explorer in order. Several outputs use exclusive creation to protect the original run. The replication interval arrays are ordered by first guess within 2 m, three-area coverage and over 5 m.

No live configuration, production weights or hardware were changed. No model was installed.
