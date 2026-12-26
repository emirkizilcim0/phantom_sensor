# Phantom Sensor · Semester 1 final summary

**20 December 2026 · Istanbul · Simulation only**

The project asks whether a robot with a 2-D LiDAR and one Wi-Fi receiver can find people in smoke, fog and unfamiliar buildings without a floor plan. The hardest case is a person who stays behind a wall for the whole mission. The robot listens to one ESP32 transmitter. It has its own pose and the LiDAR map built so far. It gets no prior floor plan and no empty-room reference. Every decision the robot makes is a trained network. Physics lives only in the simulator.

## The short answer

| Question | Answer in simulation | Main evidence |
|---|---|---|
| Can the robot find and count visible people in smoke and fog? | **Yes.** It finds 92% of visible people when 2–4 are present. With the scan cleaner, SLAM error in dense smoke is 0.15 m, down from 4.83 m. | Multi-person v4, 27 unseen missions ([project README](../../../README.md)) |
| Can Wi-Fi tell that someone hidden is moving nearby? | **Yes.** The best Wi-Fi-only model detected 511 of 540 occupied missions, with 9 false alarms in 144 empty ones. | B3c ([results through E2-0](../through_e2_0_2026-12-15/README.md)) |
| Can Wi-Fi say roughly how far away a hidden walker is? | **Partly.** Range error was 0.85 m, against 1.07 m with shuffled Wi-Fi. | [T19](../transfer_19_2026-12-18/README.md) |
| Can it say in which direction the hidden walker is? | **No, not reliably.** The bearing was within 45° on 49.5% of walks, against 40.9% with shuffled Wi-Fi. For walkers at matched ranges the funnel covers the walker about half the time. | T19, [T22](../transfer_22_2026-12-19/README.md), [T26](../transfer_26_2026-12-19/README.md), [T31](../transfer_31_2026-12-20/README.md) |
| Can it place a hidden walker within 2 m on the first guess? | **About one time in three** (33–35% on ordinary walks, 21–32% on range-matched walks). Any of three suggested points is within 2 m on 60–69% of ordinary walks. | T28–T31 fresh tests |

**Conclusion.** The system works as a person detector and tracker in harsh conditions. It also works as a through-wall presence alarm with a search aid. It is not a through-wall locator. With one transmitter–receiver link, the limit is how much direction information the simulated signal carries, not the size or design of the learner. Planted positive controls passed repeatedly, so the networks learn strong cues when they exist. With natural signals they learned almost nothing about direction. Models stopped improving after Transfer 28, and T31 measured how much room was left. That ceiling is a few points, so model training stops here.

## What is installed

Run `python -B slam/robot_rx_pygame.py` from the project root.

* **Tracker: multi-person v4, installed 7 December.** It has seven small networks with 0.63 M parameters in total:
  * a scan cleaner;
  * a smoke-trained DR-SPAAM person detector;
  * the Wi-Fi presence network v4;
  * presence and localization networks;
  * a fusion network;
  * an ID linker.

  The installation record is `slam_out/installed_system.json`. v3 is kept for rollback.
* **Search display: heatmap contours (20 December).** The purple area, cut from the T26 heatmap at the funnel's size, held the walker 82% vs 66% for the funnel on the T26 test walks (re-analysis, [report](../heatmap_display_2026-12-20/README.md)). A pink core (about 12 m²) holds it about 4 times in 10. The funnel stays as an outline.
* **Hidden-walker search: Orbit (T12, F3) is the startup default (user's choice, 20 December).** It keeps evidence from up to three stops and shows three numbered 2 m search circles from the first listen. On the same 384 T19 test walks it had the lowest median error (3.63 m) and fewest errors over 6 m (25.8%) of the models compared, with fewer first-guess hits (27.3%) than T19 (31.3%). Orbit and Lunar (T26) have not been compared on the same walks. Other searches are on keys:

  | Key | Option |
  |---|---|
  | F1 | T10 gated fusion |
  | F2 | T11 temporal |
  | F3 | Orbit, T12 mobile receiver (default) |
  | F4 | original T06 search (`--search-model default`) |
  | F5 | Lunar, T26 heatmap search area after three listens |

* **Interface.** The simulator uses the Phantom Sensor dark neon theme (`slam/phantom_theme.py`). An animated eye loading screen runs while the radio simulation starts, and a live eye sits in the panel header.
* **Not installed:** the B3c Wi-Fi presence model, and every T29–T31 checkpoint. Their weights stay in `slam_out/` as research artifacts.

### How F5 performs on fresh buildings

These results come from the T28–T31 fresh tests. Each test used 288 ordinary and 144 range-matched walks in 54 never-seen procedural buildings, with one hidden walker. The ranges cover the four tests.

| | Ordinary | Range-matched |
|---|---:|---:|
| Walker inside the funnel | 61–73% | 48–60% |
| First point within 2 m | 33–35% | 21–32% |
| Any of three points within 2 m | 60–69% | about 50% |
| First point on clear floor (>30 cm) | 72–80% | 66–84% |
| Median error | 3.2–3.9 m | 3.9–5.6 m |
| P90 error | 7.6–8.6 m | 8.3–9.0 m |
| Errors over 6 m | 23–33% | 35–45% |

In a range-matched pair, both walkers end at the same distances from the transmitter and the receiver, at least 90° apart. Only direction separates them, and that is where the system is weakest.

## How the work progressed

### October – November: building blocks

* LiDAR SLAM simulation on S3DIS maps, a robot-centred view, and the first human detection and localization models.
* Data augmentation, a redundancy-based approach, and late fusion with a veto.
* A Sionna ray-tracing channel simulator, with domain-shift work on the 3DO and HALOC real CSI datasets.
* A zero-prior pipeline: a DR-SPAAM LiDAR detector, a reference-free Wi-Fi network, and ConvGRU presence and localization networks.

### 6–9 December: multi-person system in harsh conditions

* The scan cleaner, smoke-trained detector, fusion network and ID linker produced v1, v3 and v4.
* Each version was installed only after passing a rule written before its unseen test.
* v4 found someone in 73% of clear unseen missions, with 13% false alarms. It placed hidden people within 3 m only 28% of the time.
* A cautious v5 setting halved false alarms but lost detections, so it was not installed.

### 11–13 December: testing the limits of one link

* **A receiver that senses direction: no-go.** The heading of the strongest change pointed within 45° of a hidden person 32% of the time, against 25% by chance.
* **Extra transmitters (beacon study):** median error was 6.9 m with one transmitter, 5.0 m with two and 3.0 m with three. Extra transmitters are outside the hardware constraint.
* **A0 parsing fix:** the CSI byte pairing was off by one, a bug copied from the 3DO loader. It was fixed and Wi-Fi was retrained (v5e).
* **Telling left from right behind a wall:** map plus Wi-Fi scored 79.6%, against 76.6% for the map alone. The interval crossed zero, so the test failed.
* **Complex CSI and multiple frequencies:** neither found location information beyond amplitude.
* **Simulator geometry audit:** wall boxes counted each wall twice. They were replaced by centre-line walls (v6-centreline-2).

### 14–16 December: the corrected simulator (E1, E2, V6-next)

* **E1 Stage 1:** telling which way the walker is along the route scored 0.508, against 0.510 with shuffled CSI. That fails.
  * E1.5 found an input-scaling defect and fixed it with the AM1 dynamic input.
  * Even on clean CSI the side test stayed at chance.
  * Presence was strong.
* **E2 and the body models:**
  * The wood-box body is transparent to radio.
  * Closed tissue meshes leave no paths behind the body in Sionna 2.2.
  * The hybrid physical-optics body H4-PO was used as an exploratory model.
* **transfer_02 and T05:** no Wi-Fi localization gain in new buildings. When CSI-first pretraining was used, the planted control passed. The natural signal was still worse than no CSI.
* **2-D learnability control:** passed. The pipeline learns strong planted cues.

### 17–20 December: hidden-walker search series (T06–T31)

All of these use fresh procedural buildings, locked models and paired whole-building bootstrap intervals.

| Study | Question | Outcome |
|---|---|---|
| T06 | Walking alert plus search areas in Pygame | Adopted as a search aid. No evidence that Wi-Fi picks the right area. |
| T07–T08 | Learned Wi-Fi scorer; multi-stop listening | Weak cue at most. A walking cue at one position passed; direction failed. |
| T09–T10 | Learned search areas; gated fusion | The T09 coverage rule passed (66.3%). In T10, clear first points rose 8.8 points and P90 fell 0.51 m, but hit rates were unchanged. Kept as a candidate. |
| T11–T12 | Consecutive observations; moving receiver | T12 median error fell from 4.17 to 3.03 m. First-guess accuracy did not clear the rule. |
| T13–T18 | Smaller areas, second listen, immediate correction, regions 2 and 3 | All failed their primary rules. Gains were 1–5 points with intervals crossing zero. |
| T19 | Direction and range heads | **Directional evidence passed** (49.5% vs 40.9% within 45°). The joint model failed the large-error rule. |
| T20–T23 | Ambiguity fallback, confidence, receiver motion, movement-aware fusion | All failed. In T22, moving along the route gave exactly 0.00 points of directional gain. |
| T24 | Reorder the three points | **Primary test passed** (23 large misses prevented, 4 introduced). Deployment was held because P90 regressed on the matched set. |
| T25 | Directional ranking, funnel at matched area | Failed |
| T26 | Two sectors at fixed area | **Containment passed:** 75.7% vs 66.0% for the best single sector. Not installed as two sectors. |
| T27 | Choose which sector comes first | Failed |
| T28 | One funnel per detected person | **Pygame F5 added.** The new network improved clearance by 7.6 points but missed full promotion. |
| T29 | Local correction of the first point | Failed. Clear hits changed by −0.35 points. |
| T30 | Wider choices inside the funnel | Failed both gates. On development data the gain mostly matched a geometry-only rule that moves the point inward. |
| T31 | Detect and repair a wrong funnel; optional fourth listen | Failed. Coverage changed by −0.35 points and the miss detector scored AUC 0.54. |

Across T13–T31, two studies passed their primary test (T24 and T26) and one changed the simulator (T28). None produced a gain in first-guess accuracy or large errors that held up on fresh buildings.

## Why training stops here

1. **The remaining room is small.**
   * In T31, a perfect choice among the proposed funnel corrections could add at most 3.1 points of coverage. A perfect decision on the fourth listen could rescue one walk in 288.
   * In T19, giving the model the true bearing removed all large misses, while giving it the true range removed one of 119. Direction is the missing piece.
2. **Controls show the learner is not the bottleneck.**
   * Planted cues are learned in cross-room tests (0.994 in E1.5, 0.82 in E2-0) and in 2-D (0.13–0.16 m median).
   * Natural single-link CSI shows no direction gain in E1, E2, transfer_02, T05 or T22.
3. **Refinements trade one error for another.** T29–T31 each rescued a few walks and harmed a similar number. In T30, half the drop in large errors came from moving points inward.
4. **Shuffled-radio controls point to range, not direction.** Swapping radio within a building hurts ordinary walks, for example by 14.9 points of funnel coverage in T28. It barely matters on range-matched walks.

## Limitations

* Everything is simulated. No physical ESP32 data exists yet; the hardware is not yet owned, and the pilot is paused until semester 2 ([pause note](../real_esp32_pilot_2026-12-15/PAUSED_2026-12-15.md)).
* The search tests use one hidden walker who keeps moving. Still and breathing people are invisible to the simulated radio because the body model is weak.
* The simulated body is a known weak point: the wood box is transparent and tissue meshes block all paths.
* The receiver noise level (15–30 dB SNR) is an assumption, not a measurement.
* T31 found that the training walks turn sharply at 20.24 s, but fresh walks don't. This mismatch was never corrected or tested.
* All test buildings come from the same procedural generator. The sealed sets (S3DIS Area 6, Proc_49–56) were never opened.
* Most search-series test results come from single fresh test sets. Validation gains often disappeared on fresh data, as in T21, T29 and T30.

## Future work (semester 2)

1. **Real ESP32 recordings,** using the paused pilot (`scripts/real_esp32_v2/`, eight positions per room, leave-one-position-out). This checks whether real CSI carries more location information than the simulator.
2. **More information, if the hardware constraint ever changes.** A second link would help. The beacon study suggests three transmitters would roughly halve the median error.
3. **Fine-tune on real data** the parts that already work: presence, the range cue and the multi-person tracker.
4. **If simulation continues:** fix the walking-path turn at 20.24 s, then check how many original misses multiple direction hypotheses could cover on development buildings before any fresh test. Stop if that ceiling is below 5 points.

## Housekeeping before the presentation

* **Commit the work.** Work after commit `ea7a2fc` (17 December) is not committed. That includes T11–T31 reports, `models/` additions and the Pygame changes. Commit messages should show only the author (see project rules).
* **Trained weights are not in git** (`slam_out/` and `*.pt` are ignored). Backups are under `slam_out/best_*` and `D:\Capstone Project Datasets\kiroshi_backup\`.
* **Renderer caches** live under `D:/kiroshi_cache/`.

## Where to read more

* [Reports index](../README.md), [results through E2-0](../through_e2_0_2026-12-15/README.md) and its [review notes](../through_e2_0_2026-12-15/REVIEW.md)
* [Model baseline before E1](../pre_e1_2026-12-14/README.md) and the [Pygame dashboard guide](../dashboard_2026-12-18/README.md)
* Key search studies: [T19](../transfer_19_2026-12-18/README.md) · [T24](../transfer_24_2026-12-19/README.md) · [T26](../transfer_26_2026-12-19/README.md) · [T28](../transfer_28_2026-12-19/README.md) · [T30](../transfer_30_2026-12-20/README.md) · [T31](../transfer_31_2026-12-20/README.md)
* Hardware plan: [docs/REAL_HARDWARE_PLAN.md](../../REAL_HARDWARE_PLAN.md)
