# Kiroshi Optics
## Can a robot find someone it has never seen?

**Semester 1 research report | 21 December 2026 | Simulation and recorded-data studies**

![Orbit on one recorded development listen](orbit.png)

**Short answer**  
The simulated robot can track visible people, detect some hidden movement and recommend a search area. It still makes large errors when asked to place a never-seen walker on a map. A strong signal that someone is present can coexist with several plausible positions.

**Scope**  
One fixed transmitter, one mobile receiver, online 2-D LiDAR and learned inference. This account covers the early pipelines, v1 through v6 research, all 31 Transfer studies, the current simulator and the hardware decision. This one-stop replay shows a miss. Orbit and the combined tracker can give different estimates.

---

# What the project achieved

**My assessment is that this is a strong first-semester engineering and research project.** It has a working interactive prototype, instrumented experiments, counterexamples and a clear next validation step. A requirement to reliably pinpoint an unseen person through a wall would still be unmet.

| Question | Best answer supported by the evidence |
|---|---|
| Does the system work? | Yes for simulated mapping, visible tracking and search assistance. Performance depends heavily on visibility, movement and the room. |
| Can it detect an unseen person? | In one controlled simulation, a dedicated research classifier detected 511 of 540 occupied missions. This is separate from the installed tracker and from the current walking search. |
| Can it locate them? | Orbit had a 3.03 m median error on 192 occupied walks. Its first point hit within 2 m on 33.3% and its three suggestions covered 60.4%, balancing the two sides. |
| Is Wi-Fi useful? | Yes on some walking tasks, especially distance. When candidate ranges are similar, directional evidence is often weak. |
| Can we build it? | A supervised hardware feasibility study makes sense. An operational rescue claim would require substantially more evidence. |
| Was stopping reasonable? | Yes. T31's available corrections could recover at most 9 of 288 ordinary walks, even with perfect choices. Its target required at least 15 net gains. |

## How to read this report

Pages 3 to 8 cover the prototype and its measurement contract. Pages 9 to 14 explain the radio experiments. Pages 15 to 23 follow the Transfers. Pages 24 to 30 audit the last result, assess novelty, and set out the demonstration and hardware plan. Pages 31 to 34 give historical context, the Orbit audit and a defense card.

**The key distinction for Tuesday**  
Detecting occupancy, selecting a region and locating a coordinate are separate predictions. None of their percentages can substitute for the other two. No single project-wide accuracy is defensible.

---

# The engineering question

A robot approaches an unfamiliar wall. Its scanner sees the wall. A person moving behind it changes some of the radio paths connecting a known transmitter to the robot. Can those changes tell the robot which area deserves attention before it has ever seen the person?

## What the robot can know

| Available at inference | Withheld from the search models |
|---|---|
| A fixed transmitter position and the receiver's pose in a shared frame | A complete floor plan, hidden furniture layout or a labelled room fingerprint library |
| Current and earlier LiDAR observations, estimated free space and tracker state where applicable | Future scans, the true human position, number of simulated actors or candidate choices supplied by the evaluator |
| Wi-Fi measurements collected during listening pauses | An empty-room recording of this deployment site or personal tags on the walker |

**Reference-free** means the deployed decision does not require an empty survey. The simulator can use a background channel internally to generate noise. Historical calibration experiments and privileged diagnostics deliberately use information outside this contract. The system still needs sensor calibration, trained weights and transmitter registration. “Zero prior” should always be qualified.

## Three people behind the same wall can pose different tasks

1. A person walks into view. LiDAR gives strong spatial evidence and the tracker can associate their detections.
2. They turn a corner. Motion history still supports a short prediction after the last detection.
3. A different person has stayed behind the wall since the start. History contains no observed position for that person. The system must rely on the geometry it has observed and the radio evidence.

Only the third case tests independent discovery. Later walking experiments usually impose **one never-seen walker**. A display capable of drawing four tracks does not validate four simultaneous hidden localizations.

**Evidence** | Project README, installed system record, Transfer 22 timing and Transfer 31 inference contract.

---

# How the working system fits together

## Two sensor streams meet at the tracker

**LiDAR** describes ranges to surfaces in a horizontal plane. The scan cleaner suppresses simulated contamination. Classical scan matching estimates the robot's pose and builds an online map. A learned detector looks for human returns. **CSI**, or channel state information, describes how different Wi-Fi subcarriers reach the receiver. The interactive search consumes time sequences of amplitudes during stops.

| Installed v4 network | Job | Implementation in models/ |
|---|---|---|
| Scan cleaner | Reject smoke, dirt and other false returns before mapping | scan_cleaner.py |
| Smoke-trained DR-SPAAM | Find person-like scan returns | lidar_person_detector.py |
| Wi-Fi v4 | Estimate activity around the radio link | csi_presence_free.py |
| Presence | Estimate counts and visibility using temporal context | multi_person_nets.py |
| Localization | Produce a spatial heatmap with visibility and motion history | multi_person_nets.py |
| Fusion | Reconcile counts, spatial evidence, radio and scan quality | multi_person_nets.py |
| ID linker | Associate detections over successive scans | id_link.py |

The v4 stack has about **0.63 million parameters** in seven networks. The historical CPU benchmark was about 65 ms per scan including mapping, with a scan every 182 ms. Added search heads, drawing and ray tracing have separate costs.

## Where AI ends

The networks learn detection, spatial scores, fusion and association. SLAM, timing, coordinate transforms, visibility audits and conversion of a learned distribution into display sectors also use conventional algorithms. The simulator contains propagation physics. Older branches explored analytic teachers. A strict assessment of learned inference should disclose every fixed decoder, threshold and geometric input. A blanket claim that every operation is learned would be inaccurate.

**Evidence** | README model table, slam/person_fusion_mp.py, slam/scan_matching_slam.py, models/dual_funnel.py, slam_out/installed_system.json.

---

# What actually runs in Pygame

**Multi-person v4** remains the tracker. **Orbit** is the startup hidden-walker search. It updates its ranked suggestions across up to three stops. Later studies examined alternative objectives and failure modes. Their checkpoints do not automatically replace Orbit.

| Key | Search | What changes |
|---|---|---|
| F1 | Pulse / T10 | One four-second observation with a learned radio gate |
| F2 | Echo / T11 | Overlapping observations at a stop, up to eight seconds |
| F3 | Orbit / T12 | Default. One to three stopped observations |
| F4 | Origin / T06 | Original walking alert and search suggestions |
| F5 | Astra / T26 | Heatmap search area and priority core after three stops |

## What an operator sees

The robot stops to collect 400 packets at a nominal 100 Hz. The comparison code updates eligible observations in half-second steps. It replaces the current stop's sample, retaining two earlier stops. Timing gaps outside the allowed history can reset the sequence. An arbitrary drive need not match the test route.

The heatmap expresses relative model support. A numbered circle has a 2 m radius. Circle 1 is the primary recommendation, and 2 and 3 are alternatives for the same search. The displayed distance is to an estimate. The colored sector is a search suggestion with an area budget. Its width is neither a confidence interval nor a calibrated probability.

A sector can accompany each detected track. A Wi-Fi-only alert can provide a provisional funnel. There is no guarantee every suggested center is on traversable floor. Hidden ground-truth drawings are controlled independently, so a visible estimate can remain when the simulated person is hidden from the presenter.

**Version trap** | The explicit option `--search-model default` selects Origin. Use F3 or launch without that option for Orbit. Legacy or incompatible modes can fall back to the original behavior.

**Evidence** | slam/robot_rx_pygame.py, slam/search_compare.py, models/mobile_locator.py, Transfer 28 integration checks.

---

# How success was measured

| Metric | What counts as a success | What it leaves open |
|---|---|---|
| Recall and false alarms | Fraction of occupied cases detected and empty cases triggered | A scan, a stop and an entire mission have different opportunities to trigger |
| AUC | Ranking a positive above a negative over thresholds | Operating performance at a chosen false-alarm budget |
| Bearing and range | Direction within a tolerance, or error in radial distance | A correct range can fall on the wrong side of the robot |
| First hit | First center within 2 m of the target at scoring time | The estimate may be obstructed |
| Any of three | At least one of three centers within 2 m | An operator must still decide where to go first |
| Funnel coverage | Walker center inside the displayed sector | Sector area, obstructions and point accuracy |
| Clear hit | A hit at a center with over 30 cm clearance | A collision-free path there |
| Median, P90, severe miss | Typical error, 90th percentile and fraction above 6 m | A good median can hide dangerous tail errors |

## What makes an experiment persuasive

Compare models on the same missions. Group uncertainty by building, because eight walks in one layout share geometry. Separate model fitting, validation selection and fresh tests. A frozen rule records the decision criterion before inspecting outcomes. It does not tie the robot to a particular room.

A map-only model tests whether a spatial prior is sufficient. A same-room CSI swap keeps the room but breaks the person-to-signal match. A no-person stream removes the dynamic contribution. A planted cue adds known information to test whether the learner can recover it. Each control addresses a different failure.

**Interpretation** | Some early tests balance the two sides equally. Later tables often count walks directly. Several comparisons use paired 95% intervals. A failed promotion can include a real secondary gain. An inconclusive result can reflect weak controls or insufficient precision. Fresh procedural buildings still share a generator family.

---

# Mapping, counting and tracking

The early work progressed from simulated rooms, scan matching, augmentation and late fusion to a reference-free multi-person tracker. Smoke generates false returns in the simulator. A learned cleaner protects mapping, while retraining the detector and fusion model changes the trade-off between missed people and false reports.

| Archived unseen comparison | v1 | v3 | v4 |
|---|---:|---:|---:|
| Clear, occupied scans with a report | 64% | 68% | 73% |
| Clear, empty scans with a report | 10% | 11% | 13% |
| Clear, correct head count | 54% | 59% | 60% |
| Clear, hidden matches within 3 m | 21% | 24% | 28% |
| Visible people found, 2 to 4 present | 90% | 92% | 92% |
| Dense smoke, found / false alarms | 43 / 7% | 49 / 9% | 61 / 21% |

The archive covers 27 held-out missions under six conditions, giving 162 runs. Dense-smoke SLAM error went from **4.83 m without cleaning to 0.15 m with it** in the simulated comparison. This is robot mapping error. It says nothing directly about a hidden person's coordinates. Exact counts with 2 to 4 people were only about 40 to 42% in clear air.

## Why v4 stayed installed

v3 introduced smoke-trained detection and updated downstream models. v4 improved fusion using 95 training missions, 400-scan sequences and checkpoint selection at the deployed setting. Its mean score rose from 1.011 to 1.031. False alarms rose in five of six conditions. The v3 installation record also documents a corrected operating-point comparison after the initial test.

Fusion v5 made the decision more cautious. Across conditions, false alarms fell from 15.40% to 8.81%, but occupied reports fell from 67.63% to 59.95%. Exact counts fell from 54% to 51%. That trade-off kept v4 in place.

**Evidence** | Main README, installed_system.json and pre-E1 baseline. These are archived simulation runs, separate from T31.

---

# How quickly visibility stops helping

The most important early diagnostic separated a person briefly hidden by an obstacle from someone the robot has never observed. It used **10,395 hidden moments** from the localization network's validation, without the complete deployed tracker.

| Time since LiDAR last saw the person | Share of hidden moments | Within 1 m |
|---|---:|---:|
| Under 2 seconds | 10.6% | 69.27% |
| 2 to under 10 seconds | 23.6% | 14.56% |
| 10 to under 30 seconds | 21.3% | 0.95% |
| At least 30 seconds or never | 44.5% | 0.50% |
| All hidden moments | 100% | 11.20% |

**A useful defense example**  
If a tracked walker disappears behind a corner for one scan, a good motion predictor should keep the point nearby. It could do that even with the radio unplugged. A convincing demonstration of radio localization therefore starts with a walker who stays out of sight throughout the entire route.

## Why this changed the research design

The last row of time groups mixes old tracks and never-seen people. It cannot serve as a pure never-seen baseline. Later protocols inspect body visibility throughout the trajectory, log exceptions and separate observed, recently hidden, never-seen and empty cases where applicable.

A first listening-policy audit found 40 of 392 drives crossed occupied cells and 33 of 120 occupied runs had a LiDAR sighting. Only seven scenarios stayed hidden under every policy. That subset's AUC of 0.467 was unconvincing. Route clearance, travel time and full scan histories became necessary experimental controls. On development data a GRU with concatenated context reached AUC 0.752 versus 0.732 for the earlier gated GRU. FiLM did not establish a spatial gain.

**Do not report** a jump from 0.50% to an Orbit hit rate. The network, visibility cohort, scoring unit and distance tolerance all changed.

**Evidence** | slam_out/eval_hidden.json, pre-E1 baseline and the listening audit. Earlier contaminated policy comparisons are diagnostic only.

---

# What changed in the Wi-Fi pipeline

Early experiments studied calibrated room surveys, physical scores, teacher-student training, four receivers, robot rejection and supervised fusion. They provided baselines for what extra information buys. The final operating constraint removed the empty reference and extra receivers. The radio branch now has to cope with unknown multipath while the robot itself changes the channel.

## The byte-layout repair

An off-by-one pairing in an ESP32 data path affected complex CSI. The corrected research branch rebuilt the affected data and tracked layout in model handling. A better standalone Wi-Fi score changes the input distribution to downstream models. Swapping that checkpoint into v4 without a full validation would be risky.

| Presence evaluation | Wi-Fi v4 | Wi-Fi v5 | Fixed v5e |
|---|---:|---:|---:|
| Simulated unseen F1 at own threshold | 0.5964 | 0.5851 | 0.5929 |
| Simulated recall at 5% false alarms | 45.40% | 43.88% | 45.24% |
| 3DO day 3, same target | 99.82% | 99.82% | 99.92% |
| 3DO day 3 with added interference | 97.36% | 97.46% | 99.28% |
| HALOC file 5 with interference, recall | 96.40% | 98.56% | 98.56% |

3DO and HALOC contain measured data. Interference was added for the stress tests. HALOC file 5 has no empty windows. These figures cannot validate the team's physical robot or a real through-wall coordinate estimate.

## Longer windows and abstention

The 4 s plus 10 s model scored 42.9% hidden still-person recall versus 48.1% for time-matched v5e at 5% false alarms. Only 0.18% of training samples contained at least nine seconds of history. The three-state study made confident calls on 83.8% of stops, with 66.6% accuracy on those calls. Occupied recall fell from 57.2% to 53.4%.

**Evidence** | Pre-E1 baseline. Wi-Fi v5 and the v5 fusion operating point were separate experiments.

---

# Early spatial tests and the simulator repair

## Why the first promising result needed controls

A one-stop side classifier scored about 52% from radio alone, 76.6% from a complete map and 79.6% with both. A shuffled-radio version reached 76.9%. Reconstructing the map from earlier scans alone gave 78.3%. The unseen floor distribution itself often gives away the likelier side. A proposal to shrink the funnel by 40% achieved only 13.5% and lost coverage from 74.4% to 72.7%.

The early three-stop experiment raised presence recall from 33.5% to 44.5%. Along-route accuracy stayed at 50.7% versus 50% from the map. Overlapping building areas weakened the original holdout interpretation. Complex CSI remained around chance on the corrected evaluation. With equal packet counts, multi-frequency attention on channels 1, 6 and 11 gained 2.1 points over the best single channel, with a 95% interval from -3.7 to +7.6.

## Why wall geometry mattered

Closed wall boxes applied a slab loss on both faces and consumed the ray interaction budget. The isolated extra loss was about 2.5 dB for plasterboard, 3.1 dB for brick and 7.8 dB for concrete. Correcting the radio mesh to center lines kept navigation separate. A misplaced mesh was quarantined. Loaded bounds, doorway gaps and ray checks were added. Corner grazing still differs from a thick wall.

| Diagnostic configuration | Weak links unobservable | Unobservable 2 s windows |
|---|---:|---:|
| Original boxes, depth 5 | 6 / 6 | 37 / 60 |
| Center lines, depth 5 | 2 / 6 | 11 / 60 |
| Center lines, depth 10 | 0 / 6 | 1 / 60 |

**Observability** means a position or person changes a measured signal relative to relevant variability. **Learnability** asks whether the same rule predicts position across independent rooms. Fixing the first enabled a fairer test of the second. The interactive radio worker later used different settings.

**Evidence** | Early feasibility records, observability sweep, geometry audit, phase 2, phase 3 and convergence preflight.

---

# E1 and E1.5 | The detection result

## E1 measured ahead versus behind

The revised study used corrected walls, depth 10, one million rays and 0.1 s segments. The shorter segments addressed artificial periodic energy. A cache collision was audited by reproducing configuration E. The chosen simple body was numerically stable but physically limited.

The design combined S3DIS-derived and procedural rooms. It had 684 missions, 540 occupied and 144 empty. The primary comparison used 252 complete mirror pairs in 56 clusters. **All pairs vary along the route.** They are not a test of perpendicular left versus right. In 200 pairs, clearance constraints eliminated the approach leg.

Five folds separated evaluation donors. Validation thresholds were chosen on empty missions, the spatial grid used 0.15 m cells, and the evaluator checked pair scores against synthetic answers. A CUDA interruption after 416 missions was recovered by completing the missing 268.

Full E1 achieved 50.8% versus 51.0% for shuffled CSI. The difference was -0.2 points with a 95% interval from -2.4 to +2.0. Median error was about 2.2 m, approximately map-only. Full-model recall was about 59% at 6.9% false alarms. A dedicated Wi-Fi head performed better.

## E1.5 separated the tasks

Dynamic normalization reduced the dominance of static room signatures. A deliberately inserted signal became learnable at 99.4%. Natural along-route scores remained 47.4% on clean 25 Hz, 48.8% on clean 100 Hz and 50.6% with receiver impairments, versus 51.0% shuffled.

| B3c, one simulated mission per decision | Reported occupied | Reported empty |
|---|---:|---:|
| Person present, 540 | 511 | 29 |
| Empty room, 144 | 9 | 135 |

**94.6% recall, 6.25% false alarms and AUC 0.978.** One mission means three 10 s listens, about 39 s with travel. Static empty simulations are favorable. This research run saved predictions. Its result belongs to that protocol, separate from the running v4 and Orbit models.

**Evidence** | E1 report, E1.5 decision, E2-0 B3c verification and review notes.

---

# E2 | Could the encoder or body be wrong?

## Early geometry helped in a controlled test

The RuView investigation separated relative body keypoints from a map coordinate in an unfamiliar building. It motivated checking whether the encoder needed robot and transmitter positions before it compressed the radio data. A learned scale-and-shift operation, FiLM, supplied that context.

| E2-0 architecture | Planted interaction | Clean natural CSI |
|---|---:|---:|
| A. Pooled, late geometry | 51.2% | 49.2% |
| B. Pooled, early FiLM | 82.3% | 49.8% |
| C. Tokens, late geometry | 45.6% | 47.4% |
| D. Tokens, early geometry | 50.1% | 47.0% |

B beat A by 31.1 points on the planted task. Direction balancing limited a transmitter-placement shortcut. The trained CSI-only control scored 51.7%. The token models failed the positive check under the given training budget. Six linear probes on additional complex, phase, spectral and static summaries also lacked clear transfer. E1 development data were reused.

## New positions in known rooms

Twelve rooms with eight positions each supplied 96 cases. Median error was 3.72 m for B, 3.88 m for the map and 3.35 m for simply predicting the route center. The gain over the map had a wide interval from -0.08 to +0.70 m. Swapping CSI changed zero of 96 heatmap peaks. Curves support overfitting. More positions might help, but that cause was never isolated.

The geometry audit identified six missions with intersections over 550 of 28,800 trace starts. Removing those at evaluation did not repair training contamination. Area 4 crossed folds in the secondary study. Describe that result as room-held-out. The erratum leaves the primary decision inconclusive.

## RF-0 and RF-1

All seven body candidates built on the GPU. No tested body passed the isolated shadow check at both orientations. Crossed tissue plates gave 7.6 to 8.8 dB broadside yet failed in-room convergence. Closed tissue bodies could produce deep nulls in the tested scene. This is specific to the setup.

**Evidence** | E2-0 decision and amendments, E2 pilot erratum and RF-0/RF-1.

---

# V6-next | A better physical explanation

A person's movement changes path lengths, reflections, shadowing and interference. Different locations can produce similar amplitude changes. A walker near one end of a link may affect it more, yet the same amplitude can occur on either side. Multiple subcarriers add measurements of the same environment. They do not guarantee a unique direction.

## The body candidates

The simple wood proxy could be too transparent. Closed muscle and segmented bodies could be too opaque. Joint gaps, edge count, yaw, breathing, wall clearance and even the empty-scene convention changed comparisons. H4-PO combined Sionna illumination paths with a physical-optics approximation for tissue scattering. It was a research model with unresolved validation gates.

**GPU-A** corrected the propagation phase convention, receiver height and route frame. The plate and smoothness tests still failed under the original rules. G5 numerical convergence passed in four rooms. Original cost also missed its gate. The planned full matrix was reduced to four rooms, 16 possible positions and a robot-side transmitter. Optimized extraction used shared incoming paths.

## An important result that became weaker

A privileged estimator knew the room and candidate positions. The headline pilot median was 0.66 m with 56% within 1 m and a roughly 6 m P90. A later orientation audit showed that holding yaw fixed for each position gave away position identity. In the repeated breathing comparison, randomizing orientation moved the median from **0.60 to 1.96 m** and hits from **56% to 31%**.

An earlier estimator had been described as a physical information bound. Its error could rise as an artificial signal became stronger, even without noise. It was a fallible estimator. The assumed 15 to 30 dB receiver SNR in these studies was never measured on the intended hardware.

**Lesson** | A room-specific signature can be distinguishable without providing a mapping that transfers to unknown rooms. A failure of one estimator does not prove a physical impossibility. Orientation, signal strength and priors must be varied independently.

**Evidence** | GPU-A review response and decision, GPU-B-lite orientation audit, RF report. These are exploratory simulations.

---

# V6Loc | Separating learning from sensing

## GPU-B-lite

V6Loc let spatial cells query radio evidence from each stop and produced a heatmap and zone predictions. The grid was enlarged to 14.4 m. Orientation changed per sample, with two 45-degree sectors held back. A budget fault reduced training to ten rooms. The corrected selection matched samples with and without CSI, balanced motion groups and excluded timing runs.

| Held-out buildings, 1,520 samples | Median error | Within 1 m |
|---|---:|---:|
| Full V6Loc | 2.53 m | 9% |
| Map only | 2.42 m | 10% |
| No person in radio simulation | 2.58 m | 11% |
| Shuffled CSI | 3.56 m | 6% |
| Original planted control | 2.46 m | 9% |

Mild movement gave 2.36 m versus 2.42 m for the map. Across the test, swaps moved estimates toward the donor only 51% of the time, with a 0.02 m median shift. The original “CSI only” model also received geometry and timing. Per-packet gain control removed part of the planted signal, leaving effectively one coordinate. The interpretation remained inconclusive.

## An actual two-coordinate positive control

A new strong synthetic modulation survived gain normalization. A simple CNN recovered it at 0.155 m median error and the V6 encoder at 0.134 m. Both reached 100% within 1 m and responded correctly to independent x and y swaps. This cue was deliberately structured and roughly 10 to 20 dB stronger than the assumed weak natural example. It is a software check only.

## One more familiar-room test

At 80 held-out positions in ten known rooms, correct radio improved the median by 0.50 m against swapped observations. The CSI encoder still scored 2.00 m versus 1.96 m from geometry. Fusion also reached 1.96 m. Using radio and beating an independent baseline are different standards.

**Evidence** | GPU-B-lite amendments and erratum, learnability_2d results, familiar_01 validation. The corrected sample count supersedes 1,536.

---

# T01 to T04 | Why we began the Transfers

**Transfer** is the project's name for a sequence of experiments asking what survives a change of room, walk, sensing setup or model. Each tries to answer a narrower question than “does it work?” These numbers are experiment identifiers. They do not mean that 31 models are installed, or that every stage used transfer learning.

## T01 | Balance the coordinate frame

Canonical route coordinates, reflection handling and side-balanced scoring reduced shortcut opportunities. Shared-filter fusion scored 3.953 m against 3.984 m for map and geometry. The roughly three-centimeter difference was uncertain. Gain augmentation reached 67.1% correct transverse side versus 64.9% for map plus geometry. Only 7.0% of those augmented estimates were within 2 m. A binary side score was too coarse to prove location accuracy.

## T02 | Change route, body and hypothesis count

The B2 body missed its validation rule, so H4-PO stayed primary. In 14 new buildings, a non-collinear five-stop, multi-hypothesis model scored 4.149 m versus 4.060 m without CSI. Side accuracy was 71.8% versus 63.6%, with the difference interval running from -9 to +29 points. Pretraining the radio encoder solved a planted cue at 0.158 m. Natural CSI still yielded 5.23 m.

## T03 | Ask for a useful shortlist

A map-based model learned likely hidden locations. On 14 new buildings, 38.7% were within 2 m of the first location and 75.2% of any of three. On 40 additional buildings the figures were 35.3% and 68.5%. With unchanged scan geometry the suggestions could stay fixed as the person moved. The map alone is a strong search prior.

## T04 | Ask radio to rank the shortlist

Across 28 procedural buildings, 869 hidden sites and 6,952 trials, the new map centers reached 37.43% first hits. Adding Wi-Fi reached 37.75%, compared with 36.32% shuffled. Median error moved from 2.80 to 2.76 m. Five 10 s listens did not yield a convincing first-choice advantage.

**Takeaway** | Creating plausible alternatives is easier than identifying which alternative belongs to this particular person.

---

# T05 to T08 | The walking signal

## T05 | Integrate movement and learn trust

The temporal model scored 34.2% first hits versus 31.3% for map only. The interval for the gain ran from -6.7 to +13.9 points. Shuffling radio reached 34.1% and removing the person from the radio stream reached 36.9%. The planted cue scored 53.3%. The validity head improved feasible centers from 36% to 47% at a cost to point accuracy.

## T06 | Put the search in the simulator

The walking assistant combined a stopped activity alert, scan-based proposals and a displayed funnel. Hidden-walk flags rose from 44.3% to 50.5%. Counting missed detections, first hits were 7.9%, any displayed proposal hit 19.8% and displayed funnel coverage reached 20.8%. These rates include the cost of failing to alert. Later occupied-only localization benchmarks answer a different question.

## T07 | Score regions with Wi-Fi

On 72 walks in 12 new buildings, the learned Wi-Fi scorer had a 3.73 m median and 16 first hits. The scan-based T4 scorer had a 4.08 m median and 17 hits. Better typical error did not produce more first hits. The experimental body channel needed a numerical audit before wider use.

## T08 | Three phases of controls

1. The T7 body field at 0.5 s spacing differed by 50% from the 0.125 s reference. Simplified limb motion produced large errors. A learned region covered 79.3% versus 84.6% at the same area among 227 detections. Another 205 of 432 checks were missed.
2. Development tests found a single-position walking cue around 63%. Extra stops did not establish a benefit at equal packet count. Small movement was weak and breathing effectively invisible in this worker.
3. Raw amplitude assigned two supplied endpoints correctly 68.0% versus 47.7% shuffled. The planted control reached 81.8%. Side of the radio link scored 37.6%. Near the transmitter within 3.5 m passed at 66.0%. The five-bin ranker reached 19.58% versus 19.61% for the original order.

**Takeaway** | A known-candidate comparison can work while unrestricted localization fails.

---

# T09 to T12 | Building the search options

## T09 | Improve the proposals first

The learned generator gave a walker more chances to be covered. Predicting transmitter proximity was added as auxiliary supervision.

| Same T09 test | First within 2 m | Any three | Median | P90 |
|---|---:|---:|---:|---:|
| Previous T4 proposals | 22.6% | 53.9% | 4.36 m | 7.53 m |
| New scan model | 29.1% | 62.8% | 4.10 m | 7.70 m |
| Radio plus near/far | 33.9% | 66.3% | 3.84 m | 8.04 m |
| Same model, CSI shuffled | 23.1% | 53.3% | 4.83 m | 7.95 m |

The proposal rule passed. The stronger scan baseline made the incremental radio claim less certain. Wi-Fi without the extra distance loss also reached 66.3% any-three. The auxiliary loss cannot take sole credit.

## T10 | Pulse learns when to trust the radio

On 24 independent layouts, clear centers rose from 55.2% to 64.0%. P90 fell from 7.88 to 7.36 m. Severe errors dropped from 116 to 100 of 480 observations. At a fixed decoder, gating reduced P90 by 0.35 m versus unrestricted radio. Confidence intervals still allowed losses beyond the coverage allowance.

## T11 | Echo combines consecutive windows

At one stop, the temporal model reached 27.9% first hits versus Pulse's 26.0%. Any-three coverage was 59.4% versus 59.1%. P90 worsened from 7.55 to 7.64 m. Radio history offered no decisive improvement to the first choice.

## T12 | Orbit listens from multiple positions

In 24 fresh buildings and 192 walks, median error fell from 4.17 m for Pulse at the final stop to 3.03 m. It also beat listening three times at the final position by 0.73 m on the median. The primary first-choice improvement remained uncertain. Later timing and equal-LiDAR tests were needed to isolate movement.

**Takeaway** | The menu preserves different sensing strategies. Their numbers are not a performance ranking across identical rooms.

---

# T13 to T16 | Smaller areas and lower risk

## T13 | Prioritize a smaller patch

A T12 sector averaged 34.85 square meters with 54.69% containment on 192 walks. Ranking T12 cells reduced area to 24.20 square meters at the same observed coverage. T13's learned priority cells covered 54.17% there. A disconnected set of cells can use less area than a continuous wedge. The new network did not beat the simpler priority scheme.

## T14 | Learn a joint spatial distribution

| On 256 walks | Median | P90 | First hit | Any three |
|---|---:|---:|---:|---:|
| T12 | 2.54 m | 6.68 m | 42.6% | 71.5% |
| T14 | 2.31 m | 7.09 m | 42.2% | 74.2% |
| T14 map only | 3.07 m | 6.52 m | 31.3% | 62.9% |
| T14 shuffled radio | 3.33 m | 7.48 m | 30.9% | 60.9% |

These are meaningful radio comparisons for simulated walkers. The long tail and clearance still blocked replacement. Ranked T14 cells covered 72.3% at 21.86 square meters. Simply narrowing the sector to 70% width reached only 54.7% containment.

## T15 | Predict risk and physical feasibility

In 40 new buildings and 320 walks, T15 produced 81% clear centers versus 61.7% for T12. Errors above 6 m fell from 24.7% to 20%. However, first hits fell from 33.4% to 28.8% and any-three from 67.2% to 55.3%. A warning caught 41 of 64 severe misses in 125 warnings. The competing objectives required a safeguard.

## T16 | Listen longer only after a warning

The conditional policy yielded 106 first hits versus 97 for immediate T14, with 59 severe errors versus 69 on 256 walks. P90 change was -0.24 m with a 95% interval of -0.80 to +0.22. Waiting changes the walker's target position. At a common endpoint the first-hit rates were 36.7% versus 33.6%. The repeat and swapped controls weakened the case for a radio-specific fix.

---

# T17 to T19 | Why big errors persist

## T17 | Correct without waiting

The model used three pose-aligned listens to estimate location, clearance, hit probability and risk of a miss above 6 m. First hits rose from T14's 37.2% to 39.1%. Any-three fell from 65.6% to 58.1%. P90 improved by 0.16 m, short of the 0.30 m target, with an interval spanning zero. The main location and the alternatives need separate protection.

## T18 | Improve the backup regions

T18 reused 832 walks in 104 training buildings. On 384 new walks, the alternatives raised any-three coverage from 253 to 258, a gain of 1.30 points with an interval from -2.60 to +5.21. Coverage with a clear center dropped 3.65 points. Neither the desired five-point gain nor the clearance safeguard was met.

## T19 | Separate distance from direction

The models used 16 angular sectors, eight receiver-range bins and a joint spatial correction. The standalone models and the final position output have different scores.

| Same T19 walks | Correct Wi-Fi | Shuffled Wi-Fi |
|---|---:|---:|
| Standalone receiver-range mean absolute error | 0.85 m | 1.07 m |
| Standalone bearing within 45 degrees | 49.5% | 40.9% |
| Joint first point within 2 m | 31.3% | 18.5% |

The bearing gain of 8.6 points had a 95% interval of +3.9 to +13.3. A model without the extra matched loss scored 50.8%. When told the two possible directions, the model assigned 40 of 49 pairs correctly. The **81.6%** requires supplied candidates. It is not open-search accuracy.

**The decisive diagnostic**  
Of 119 errors above 6 m, 96 were more than 90 degrees off. Substituting perfect range left 118 large misses. Substituting perfect bearing left zero. This uses privileged truth to diagnose the error. It does not show how to infer the correct bearing.

**Takeaway** | Wi-Fi contributed on ordinary walks. Distance alone left multiple possible positions.

---

# T20 to T23 | Is movement itself useful?

## T20 | Stress-test similar distances

In 32 new buildings, pairs had bearings at least 90 degrees apart while ending within 0.50 m of one another's transmitter and receiver ranges. This removes much of the easiest distance clue. Conservative fallback reduced large errors from 39.5% to 21.9% but lost first hits from 33.6% to 18.0%. Any-three fell from 66.4% to 46.1%. Predicting inward can protect the tail while missing people farther out.

## T21 | Change only the order

A confidence model switched 18 first choices among 384 walks. Seven new 2 m hits cost three previous hits. First accuracy rose from 38.3% to 39.3%, with the difference interval spanning zero. Any-three stayed at 67.4% by construction. Severe errors shifted from 91 to 90. P90 increased 0.038 m. Confidence estimates alone did not solve the ambiguity.

## T22 | Hold LiDAR and listening time constant

The same 256 walks were replayed with the receiver stationary and on a 1 m plus 1 m L route. Both listened three times for 4 s over 20.25 s. Only the common final scan was encoded. The radio schedule aligned the last packet to the scored position. The two routes each achieved **93 / 256 within 45 degrees**, or 36.3%. Difference 0.00 points, paired interval -4.69 to +4.69.

The predeclared five-point improvement was outside this interval. A different trajectory, antenna or environment could behave differently. Historical training observations still used older timing.

## T23 | Retrain with corrected timing

With 152 new layouts across splits, the model used early geometry, causal accumulation, reliability and switching. On ordinary moving tests, first hits rose from 38.3% to 39.6%, P90 rose from 8.04 to 8.05 m and any-three stayed at 70.8%. On the matched set, severe misses rose 5.2 points.

**Correction to the record** | A fresh CUDA replay refuted the suspicion that the T20 stationary receiver had moved. A separate timing problem was real. T12 to T21 labels led the rendered body by a median 0.33 m. CUDA and CPU renders also differed. T23 used CUDA consistently. The original studies remain historical results.

---

# T24 to T27 | What belongs in a funnel?

## T24 | A safer first region

On 384 ordinary walks, reordering an existing list reduced severe errors from 90 to 71. It saved 23 and introduced four. Median error fell from 2.82 to 2.38 m and first hits rose from 40.6% to 43.5%. The primary rule passed. On 192 range-matched walks, P90 increased by about 0.053 m, triggering the deployment hold. The later Astra display uses this ordering as a component.

## T25 | Pay attention to area

In larger 12 to 13 m square windows, bearing hits rose from 53.5% to 55.9% on ordinary walks but fell from 40.3% to 35.4% on matched walks. Equal-area ordinary containment went from 65.3% to 64.9%. High-coverage mode reached 87.5% by increasing mean area from 33.2 to 67.0 square meters. Doubling the floor to inspect changes what the percentage means.

## T26 | Represent two plausible directions

| Same total area per walk | Ordinary, 288 | Matched, 144 |
|---|---:|---:|
| Existing adaptive sector | 55.2% | 38.9% |
| Optimized single sector | 66.0% | 53.5% |
| Two sectors, swapped Wi-Fi | 61.5% | 56.3% |
| Two sectors, correct Wi-Fi | 75.7% | 57.6% |

Two sectors won the containment test against the original. The three candidate points stayed fixed. The union is helpful when plausible directions are separated. **75.7% is a two-sector result.** The historical one-funnel display deliberately trades some coverage for a clearer association between each track and its search area.

## T27 | Choose which sector to inspect first

First-sector coverage moved from 45.8% to 49.0% ordinary and 43.8% to 47.2% matched. Ranking by predicted mass alone reached 48.6% ordinary, and selecting the larger sector reached 48.6% matched. The new ranking failed its criteria. The total region union did not change.

---

# T28 to T30 | Keep one funnel per person

## T28 | Separate interface success from model success

The Pygame change passed checks for zero through four track outputs, display toggles and 24 comparisons with the single-sector reference. Multiple tracks were injected for part of this check. The new T28 network missed promotion. The **baseline columns below represent the historical single-sector Astra configuration** on T28's occupied walks.

| T28 evaluation | Astra ordinary | New ordinary | Astra matched | New matched |
|---|---:|---:|---:|---:|
| Funnel contains target | 60.8% | 62.5% | 59.7% | 56.9% |
| First within 2 m | 34.4% | 33.3% | 22.9% | 23.6% |
| Any three within 2 m | 64.9% | 64.2% | 52.8% | 52.8% |
| First center clear | 79.9% | 87.5% | 80.6% | 84.0% |
| Median error | 3.87 m | 3.50 m | 5.49 m | 5.52 m |

T28's intact radio beat shuffled radio by 14.9 points in ordinary funnel coverage and 6.6 in first hits. In the matched challenge the corresponding changes were +0.7 and -4.9. This supports a useful distance-related cue. It does not establish reliable bearing.

## T29 | Local corrections inside the sector

Across 36 ordinary and 18 matched buildings, first clear hits moved from 82 to 81 of 288 and from 20 to 22 of 144. Ordinary first hits stayed at 35.1% and any-three stayed at 69.1%. The sector was held fixed. Tiny local steps rarely solve the wrong direction.

## T30 | Permit long jumps

The selector made 87 switches of at least 2.4 m. Severe errors fell from 72 to 70 ordinary and 52 to 51 matched. First hits fell from 94 to 89 and 34 to 31. A geometry-only comparison exposed an inward bias. Moving toward the middle reduces some long errors without learning where this person actually is. Both gates failed.

**Takeaway** | Better physical clearance, better containment and better first points can disagree. Each must be reported.

---

# T31 | Should the robot listen again?

T31 tried to detect a wrong sector, generate alternatives and decide whether another four seconds at the final pose would help. The first three radio windows ended at 3.99, 10.99 and 20.24 s. A possible fourth ended at 24.24 s. The person kept moving. All decisions were scored at the same final time, including those that skipped the fourth observation.

| Coverage at 24.24 s | Ordinary, 36 buildings | Matched, 18 buildings |
|---|---:|---:|
| Keep original Astra sector | 180 / 288 | 69 / 144 |
| Correct with three listens | 178 / 288 | 71 / 144 |
| Always use four | 180 / 288 | 71 / 144 |
| Learned decision | 179 / 288 | 71 / 144 |
| Repeat third packets for learned actions | 178 / 288 | 72 / 144 |
| Swap fourth packets for learned actions | 178 / 288 | 70 / 144 |

The miss detector's AUC was 0.544 ordinary and 0.533 matched. On ordinary walks the policy chose 40 extra listens, rescued five and harmed six. Its change was -0.35 points, interval -2.08 to +1.39. On matched walks it chose 26 extra listens. Three rescues and one harm gave +1.39 points, interval -1.39 to +4.86. Skipping the extra window gave the same total there.

## Why the stop decision was justified

The model had little useful choice. An ideal selector among its proposed sectors could cover only nine more ordinary cases, a maximum +3.13 points. A perfect choice between its skip and listen outcomes would reach 181 of 288, just one above keeping Astra. These are limits of the candidates and trained actions tested here.

The first point never changed. For 34 of 108 missed ordinary cases the audited fixed-area sector family could not cover both person and point one. For 74 a solution existed, but the model rarely proposed it. A further data issue remains. At the extension boundary, 340 of 512 training walks turned over 45 degrees versus zero of 288 fresh ordinary walks.

**Decision** | T31 did not replace the T26 reference. Orbit remains the final main choice. A future experiment should fix motion continuity and broaden the candidate set before spending time on a new selector.

---

# A fresh audit of the 432 saved walks

I regrouped the T31 walk-level file by whether the original Astra sector covered the person at 24.24 seconds. No predictions or thresholds were changed. These are descriptive checks of previously evaluated cases. The analysis uses the true endpoint after the fact.

| Original sector at scoring | Walks | First under 2 m | First over 6 m | Median |
|---|---:|---:|---:|---:|
| Ordinary, inside | 180 | 98 | 23 | 1.80 m |
| Ordinary, outside | 108 | 3 | 71 | 7.07 m |
| Matched, inside | 69 | 42 | 7 | 1.67 m |
| Matched, outside | 75 | 4 | 58 | 7.45 m |

## Where the largest errors went

**71 of 94** ordinary severe misses and **58 of 65** matched severe misses occurred when the person was outside the original sector. That is 75.5% and 89.2% of the severe misses. Even inside the ordinary sector, 23 first estimates were more than 6 m away. Containing the target and locating it precisely both matter.

Sector and point are linked by design. This association cannot establish that changing the sector alone would correct the point. A circle centered just inside a sector can also extend across the edge. That is why three ordinary first choices were close even though the walker was outside.

## A timing check

At the third observation, original coverage was 188 of 288 ordinary and 74 of 144 matched. Holding the same prediction four seconds later gave 180 and 69. Comparing a delayed model directly with an immediate score can mix two effects, the decision quality and how far the person moved.

**Research decision** | Improve the ability to propose a substantially different bearing and an associated point together. Evaluate it before forcing an output inside the incumbent sector. A narrower wedge around the same wrong point can make the picture look precise while excluding the person.

**Evidence** | Companion walk audit, derived from transfer_31/walks.csv. All 432 policy errors equaled their corresponding original first-point errors.

---

# What has been demonstrated?

## Three defensible successes

1. **Integrated perception.** The system combines scan cleaning, online mapping, human detection, count fusion, spatial localization, identity tracking and stopped radio observations. It can demonstrate the difference between direct observation and an unverified search hypothesis.
2. **Radio evidence beyond a map prior.** The B3c presence result, T08 transmitter proximity, T14 map and swap comparisons, and T19 receiver range collectively justify continuing radio research. They do not establish a single general detection or ranging accuracy.
3. **A measured design trade-off.** T26 showed how to cover separated hypotheses at fixed area. T28 made the one-person display understandable. T31 quantified how few misses the available correction actions could possibly recover.

## The strongest realistic scorecard

| Use case | What to say |
|---|---|
| Mapping in simulated smoke | The cleaner made a large difference in the tested simulation. Real smoke remains untested. |
| Visible multi-person tracking | 92% visible-person recovery on the cited benchmark. Exact multi-person counts are materially harder. |
| Never-seen presence | Strong research result under controlled conditions. The actual demo uses a different backend and checkpoint. |
| Single-funnel advice | Across T28 to T30 ordinary baseline tests the original sector covered 60.8%, 72.6% and 61.8%. First hits were 34.4%, 35.1% and 32.6%. |
| Hard direction challenge | Corresponding first hits were 22.9%, 20.8% and 23.6%. The T31 delayed test has a different scoring time. |
| Reliable two-dimensional location | Unresolved. Errors above 6 m are frequent. A recommendation should be verified independently. |

These percentages come from different experimental tasks. A presence score from one dataset multiplied by a location score from another would not yield a valid end-to-end success probability. That measurement needs a common set including occupied, empty, visible-only and missed-alert cases.

**Assessment** | A strong engineering demonstration and a credible negative finding can coexist. The original aspiration remains an open research objective.

---

# What is original about the work?

**A defensible contribution is the evaluation and integration under a demanding combination of constraints.** Prior work already includes through-wall sensing, passive tracking, mobile radio imaging and single-antenna CSI learning. A targeted literature check cannot establish that no one has ever tested this exact combination.

| Prior work | Why it matters for this comparison |
|---|---|
| [Wi-Vi, Adib and Katabi, 2013](https://web.stanford.edu/class/cs244/papers/adib-sigcomm13.pdf) | Wireless detection of movement behind walls predates this project. Its interference-cancellation setup differs from the stopped amplitude input here. |
| [Widar2.0, Qian et al., 2018](https://cswu.me/papers/mobisys18_widar2.0_paper.pdf) | Passive tracking with one Wi-Fi link already exists. The paper describes a receiver with three antennas. One link does not always mean one antenna. |
| [TWPalo, 2020](https://doi.org/10.1016/j.comcom.2020.04.030) | Passive Wi-Fi localization of a moving person through a wall is an existing research goal. |
| [UCSB Mostofi Lab, RF sensing](https://web.ece.ucsb.edu/mostofi-lab/overview/Imaging.html) | Mobile through-wall imaging and magnitude-based tracking have precedents. The target, measurement geometry and observation budgets matter. |
| [Two-way CSI localization, IEEE Access, 2026](https://doi.org/10.1109/ACCESS.2026.3651725) | A single-antenna passive receiver can exploit paired DATA and ACK paths for reference-point localization. Those signals and labels differ from a moving receiver in an unfamiliar building. |

## The claim I would defend

“We built and evaluated a simulated search assistant with one robot-mounted receiver, one fixed transmitter, online LiDAR and no empty-room survey. We tested how much radio measurements add after controlling for map geometry, distance, visibility and listening time. We found useful range and search evidence, and quantified when the robot still selects the wrong direction.”

This is a project contribution. It does not assert priority over the field. The cited works are technical precedents, not a leaderboard. Their equipment, data, target visibility and metrics differ. The review was targeted and does not establish patent novelty.

---

# What the simulator proves on screen

![A live simulated scene from the Windows performance preview](../kiroshi_smooth/live.png)

**Read the image in layers.** The map comes from sensing and display state. A visible track can be strongly supported by LiDAR. The radio indicator describes activity. The sector and circles are search hypotheses. Turning off the ground-truth overlay removes the evaluator's answer from view.

## Performance without changing weights

The Windows preview at 1340 by 840 with live Sionna synthesis averaged 59.8 display frames per second after startup. Median frame time was 16.61 ms, P95 was 17.56 ms and P99 was 18.66 ms. The first 400 packets arrived about 7.48 wall-clock seconds after key release. A four-second simulated listen can take longer than four real seconds.

An ordered worker computes sensor steps while the screen draws the latest completed snapshot. Camera smoothing affects display coordinates. In the headless recorded Origin replay rerun for this report, all 279 compared arrays matched exactly over 54 steps. This supports the threading change on that input. It does not verify new-room accuracy or guarantee sustained 60 FPS.

**Evidence** | kiroshi_smooth timing.csv and live.png, simulation/v6next/ui_parity.py. The cover is a separate Orbit development replay. Performance figures predate the final model choice.

---

# Is real hardware a sensible next step?

**Yes, as a feasibility study.** The highest-value uncertainty now is whether the intended radio hardware exhibits useful, repeatable changes across locations, subjects and rooms. Public measured recordings establish experience with real CSI. They do not validate this robot. No completed physical pilot was found.

## Follow the prepared pilot before scaling

1. **Bench test.** Register transmitter and receiver height, position and orientation. Log raw ESP32 rows, layout flags, timestamps, gain, packet loss, clipping and stationary noise. Check the corrected parser against known packets before converting to amplitude. Preserve raw complex samples for offline comparisons.
2. **Synchronize.** Log robot motion, settling, listening boundaries and LiDAR scans. Verify clock alignment at each endpoint. Reject missing scans, target annotations, packet gaps, wrong window order, visible targets and aborted trials under the written quality rules.
3. **Use the v2 design.** Two rooms, preferably in distinct buildings, eight hidden marks per room, two activities and straight versus L routes. Three randomized blocks yield 96 occupied trials per room. Add 12 empty and eight visible-passerby trials per room. Each route has three 10 s listening stops.
4. **Separate the tasks.** Test repeat visits to a mark, leave-one-position-out in a familiar room, then train on one room and test on the other in both directions. Keep all data from the same trial together. Report actual false alarms and uncertainty. Two rooms establish feasibility only.
5. **Add a separate walking study.** The v2 activities are seated breathing and small standing shifts. A direct Orbit validation needs continuous walks, three 4 s stops, timestamped endpoints, realistic clutter and empty periods. Freeze this extension before collecting its test data.

**Conditions for proceeding** | Use consenting participants in controlled spaces. Obtain the required institutional clearance before human recordings. Provide a manual stop and independent verification. Never use an empty prediction to clear a building. Do not run a hazardous smoke trial to imitate the simulator.

**Status** | The v2 protocol, standalone recorder and checks are prepared. The hardware-free rehearsal was interrupted and archived. No work was restarted for this report.

---

# What to do after Tuesday

## Keep the current demonstration stable

Preserve v4 and Orbit as a known working combination. Keep a copy of the weights, the configuration, the environment and a labelled recorded replay. The repository excludes many weights and caches. A clean source checkout alone may not reproduce the demo. Run the actual launch path on the presentation machine before the session.

## A decision tree for the next semester

| Observation | Recommended decision |
|---|---|
| Empty, robotic motion or visible passersby trigger many alarms | Fix recording quality, activity labels, negative examples and threshold calibration before localization. |
| Presence transfers but position fails in a familiar room | Measure signal repeatability and the effect of motion and orientation. Do not scale another coordinate network yet. |
| Known positions work but held-out positions fail | Report fingerprinting separately. Collect spatially diverse data and test interpolation without room labels. |
| Familiar rooms work but new buildings fail | Study domain shift across wall materials, transmitter positions, people and days. Keep final buildings sealed. |
| Bearings remain ambiguous at matched range | With the current constraint, emphasize search assistance. If scope changes, compare a second spatially distinct link against the same baseline. |

## If there is time for one more simulation experiment

Fix the 20.24 s trajectory discontinuity. Use several internally diverse point-and-sector pairs while retaining one visible funnel. On development buildings, count original misses reachable by any candidate. If the available choices cannot meet the improvement target, stop before selector training. Otherwise test a learned ranker against geometry-only, map-only, same-room shuffle and fixed-area alternatives.

Predeclare a primary endpoint such as reduction in first errors over 6 m while retaining 2 m hit rate, clear hits, area and latency. Keep ordinary and range-matched results separate. Include all missed detections and empty opportunities in a distinct end-to-end trial. For real use, report false alarms per hour and time to first useful recommendation.

**Bottom line** | Further experiments should change the evidence the robot gets or the choices it can make. The last three Transfers provide little justification for another small reranker on the same outputs.

---

# Evidence and reproducibility

This report summarizes the project state on 21 December 2026. It uses the working tree, including local records that may not exist in a clean clone. The accompanying evidence index links the project sources by stage. Original decisions remain preserved, including older conclusions superseded by errata.

| Question | Start here, relative to the repository |
|---|---|
| What runs? | README.md, slam_out/installed_system.json, slam/robot_rx_pygame.py and models/mobile_locator.py |
| Earlier tracking and radio baselines | docs/reports/pre_e1_2026-12-14, slam_out/eval_hidden.json |
| Visibility, policies and FiLM | slam_out/active/report.md and adaptive_sensing/report.md under slam_out |
| Geometry through E2-0 | docs/reports/through_e2_0_2026-12-15, its CATALOGUE and REVIEW |
| Body models and E2 caveats | slam_out/v6/e2_pilots, body_rf under v6 and docs/reports/body_candidates_2026-12-15 |
| GPU-A, GPU-B and controls | slam_out/v6_next, its GPU-B erratum and the corresponding docs/reports/v6_next folders |
| T01 to T31 | The companion index maps each number to the actual study folder, including T08's three phases. |
| Current simulator and hardware | docs/reports/kiroshi_smooth and real_esp32_pilot_2026-12-15 under docs/reports |

## What was checked for this synthesis

The review reconciled installed versions, source code, archived summaries and corrections. The Orbit audit rescored 192 saved predictions. The T31 audit uses 432 rows. The synchronous versus threaded replay was rerun. The report does not claim an independent rerun of every historical model, ray trace, split audit or bootstrap. External technical sources are linked in the originality section.

**How to reproduce the two lightweight checks**  
From the project root, run `python -B simulation/v6next/ui_parity.py` with the local simulator dependencies and recorded stream. The report folder contains the T31 walk data snapshot and check script. Run `python check_walks.py` and `python check_orbit.py` there. The published results remain traceable even when large training artifacts are offline.

---

# Appendix | Earlier pipelines in context

The original project record contains calibrated, multi-link and prior-assisted branches. They answer useful questions about the resources that simplify localization. They must stay separate from the no-survey single-receiver system described on the cover.

## Historical benchmarks

| Experiment | What it found | Why it differs |
|---|---|---|
| Physics and learned scores | Across eight walking sessions, learned recall was 95.5% at 11.4% false alarms. Bistatic median error was 1.01 m versus 1.20 m for a mean-position baseline. | Reference choice had a large effect. The analytical position estimate and trained detector were separate. |
| Room adaptation | Leave-one-recording-out localization with tracking reached 0.57 m median and 3.32 m P90. Survey mean was 1.75 m median and 2.19 m P90. | The room was already surveyed. Better median error coexisted with a worse tail. |
| Four receivers | Pose-aware zero-shot recall reached 100% with F1 of 0.977. Top-one 1 m cell accuracy was only 10.6%. A robot survey cut robot-only false positives from 9.6% to 3.2%. | Additional receivers and an optional survey change the operating assumptions. A cell hit differs from a radial tolerance. |
| Early robot-carried receiver | One held-out north mission gave 49% hidden reporting and 1.29 m median hidden position error when reported. Empty periods triggered reports about 30% of the time. | Conditional error omits missed detections. A single mission gives limited evidence of transfer. |

## Other hypotheses investigated

Historical antenna and beacon studies explored whether extra spatial information would help. The project summary reports 32% within 45 degrees using the strongest change, compared with a 25% chance reference. In the separate beacon simulation, median errors were 6.9, 5.0 and 3.0 m with one, two and three transmitters. These comparisons motivate a future equipment study. They are not forecasts for the current robot.

**Evidence** | Main README sections on measured 3DO training, analytical baselines, teacher distillation, room adaptation, the multi-link pipeline and robot-carried receiver. See the 20 December project summary for the antenna and beacon review.

---

# Orbit | Why I chose this model

**Orbit suits an operator who needs a suggestion after the first listening pause and an update as the robot explores.** It has a clear sensing schedule and can run on partial history. The choice rests on that behavior and the measured median error. The project never established a universal ranking across all Transfers.

## What the model remembers

A four-second listen supplies 400 packets on 52 amplitude channels, a two-channel 96 by 96 local scan representation, the transmitter offset and a timestamp. The per-stop encoder supplies a spatial prior, standing suitability and gated radio features. The T12 model shifts earlier spatial evidence by the robot's translation in a common map frame, then learns what to retain based on the new input, motion and elapsed time.

That alignment is important. If the robot moves one meter, a stationary wall should not appear to be a walking person. The walker may also move between stops. Training supervises endpoint location and displacement. Three trained models contribute to the result. The decoder ranks three suggestions on a 24 by 24 grid with 0.6 m spacing. Each choice is returned in map coordinates.

## Recreate the research route

| Simulated time | Robot and observations |
|---|---|
| 0 to 4 s | Stop at A. Receive 400 packets and a scan. |
| 4 to 7 s | Move 1 m and settle. |
| 7 to 11 s | Listen at B. |
| 11 to 16.25 s | Turn 90 degrees, move 1 m and settle. |
| 16.25 to 20.25 s | Listen at C. Score the walker at the endpoint. |

The walkers continued during travel. The training, validation and test splits had 24, eight and 24 layouts respectively, with eight walks per layout. Fingerprints were checked and models locked. The audit found no scheduled LiDAR exposure or body intersection in this test. The routes were feasible by construction and pose registration was assumed accurate. Arbitrary driving, SLAM drift and false alarms need separate tests.

**Evidence** | T12 PLAN, METHOD and lock, models/mobile_search.py and mobile_locator.py. The local checkpoint and network source both matched the T12 hashes.

---

# Orbit | What the measurements support

**I rescored all 192 saved T12 walks.** This is an audit of the original experiment. First and any-three percentages balance the two lateral sides. Median and P90 use the actual distances without reweighting. Each case contains a walker.

| Same endpoints | First under 2 m | Any three | Median | P90 |
|---|---:|---:|---:|---:|
| Last scan only | 21.3% | 56.0% | 4.70 m | 7.17 m |
| Pulse at C | 26.8% | 61.3% | 4.17 m | 7.39 m |
| Orbit at C only | 26.2% | 59.6% | 4.26 m | 7.24 m |
| Three listens at C | 32.1% | 60.2% | 3.75 m | 7.42 m |
| Orbit at B and C | 35.1% | 64.7% | 3.42 m | 7.45 m |
| Orbit at A, B and C | 33.3% | 60.4% | 3.03 m | 7.32 m |
| Earlier radio swapped | 29.6% | 57.0% | 3.55 m | 7.25 m |

**Raw counts** | The first point was close on 63 walks. Point two added 29 more and point three another 24. That left 76 with no close suggestion. The first estimate was over 6 m away on 48 walks. A clear hit among all three reached 54.6% with side balancing. Floor clearance alone does not prove accessibility.

## Which result is solid?

Across 10,000 paired building resamples, the median reduction versus Pulse was 1.14 m with a 95% interval of 0.25 to 1.72 m. The corresponding reduction versus staying put was 0.73 m with an interval of 0.04 to 1.45. The primary first-hit gain over Pulse was +6.46 points with an interval of -0.13 to +13.24. Versus stationary it was +1.15 points, interval -4.58 to +7.14. The promotion rule failed.

Earlier scans also changed. Shuffling earlier radio alone produced an uncertain first-hit difference. Two stops did well in an exploratory comparison. The later timing audit found historical label lag. Claim a lower median in this benchmark. Whether movement helps through Wi-Fi alone remains unsettled.

---

# Defense card | Four results to remember

## 1. Seeing a person and locating a hidden walker

The v4 multi-person benchmark recovered 92% of visible people with two to four present. It does not answer the hidden-walker question. The separate B3c presence study detected 511 of 540 occupied missions with nine alarms in 144 empty ones. That research result used three ten-second listens.

## 2. What Orbit adds on its own test

Orbit reduced the median first-point error from Pulse's 4.17 m to 3.03 m. On the same walks, Pulse had 61.3% any-three coverage versus Orbit's 60.4%. This explains the decision honestly. Orbit had better typical point error and supported history. It did not win every metric.

## 3. What the operator gains by checking alternatives

Of 192 walks, the first point was within 2 m on 63. Checking the second and third as well increased that to 116. The alternatives added 53 recoverable cases. There is no evidence the operator always knows which alternative is correct.

## 4. What later Transfers taught us

At matched ranges, T22 found 93 of 256 bearings within 45 degrees for both routes. T31 showed that its proposed sector replacements had too little potential to reach their target. These tests explain why selecting the last experiment number would be a poor version policy.

**Optional display comparison** | F3 Orbit focus highlights blue high-scoring cells using roughly 70% of its standalone sector area. F5 Astra has a separate purple heatmap area and pink priority core. On previously used T26 walks, the drawn heatmap covered 82.3% ordinary versus 66.0% for the equal-area wedge, and 65.3% versus 53.5% matched. The area can break into several pieces. This was a display reanalysis with no new training. None of those values is Orbit accuracy.

**Closing line** | “I built a robot that recommends where to search, then tested whether the recommendation comes from the map, recent history or Wi-Fi. The limits of that evidence are part of my result.”
