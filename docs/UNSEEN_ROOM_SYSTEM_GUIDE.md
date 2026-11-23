# Unseen-room human detection and localization: system guide

This guide covers the whole system: what each model does and why, how the probabilities
in the viewer are produced and what they mean, how calibration works in simulation and in
a real experiment, how the code fits together, the measured results, and what is still
unsolved. Each claim cites the file that implements it. Numbers are from the runs saved in
`slam_out/` on 22 Nov 2026.

---

## 1. The problem in one paragraph

A mobile robot maps a room with LiDAR SLAM. Fixed ESP32 boards exchange Wi-Fi packets 100
times per second, and every received packet carries **CSI** (channel state information):
the amplitude on each of 52 OFDM subcarriers. A person moving in the room changes the
multipath propagation, so the CSI changes. The system must decide **whether a human is
present** and **where (which floor cell)**, in a room it was never trained in.

The robot is itself a moving metal object that also disturbs the CSI, so "something
moved" is not enough. The robot's pose, however, is known from SLAM, and the system uses it.

---

## 2. Hardware and its simulated equivalent

| Real system | In the simulation | Where |
|---|---|---|
| 1 ESP32 transmitter (Tx), 100 packets/s | Sionna RT transmitter, 2.4 GHz, isotropic antenna | `sionna_new_room_experiment.py`, `build_scene` |
| **4 ESP32 receivers** (Rx 0–3) on the walls | 4 Sionna receivers. Rx 0 is the original link; Rx 1–3 are wall-mounted (`extra_receivers`) | `receivers()` |
| CSI: 52 subcarriers, 312.5 kHz spacing, amplitude only | `paths.cfr(...)` at the same frequencies; amplitude kept | `generate()`, `trace()` |
| Receiver noise | Gaussian, 2% of the mean empty-room amplitude, per receiver | `--noise 0.02` |
| A walking person | Wooden box 0.45 × 0.24 × 1.72 m on a smooth elliptical route | `HUMAN`, `route()` |
| The robot | Metal box 0.55 × 0.36 × 0.37 m on its own route | `ROBOT` |
| LiDAR SLAM map | Room size, walls, obstacle rectangles stored in each recording | `room`, `obstacle_xy`, `obstacle_size` |
| Robot pose from SLAM | Robot position per packet (`robot_xy_t`, `robot_present_t`) | recording files |
| Empty-room calibration | First 8 s of every recording are empty (`calibration_packets = 800`) | `--calibration-seconds 8` |
| Robot setup drive (calibration step 2) | `robot_survey` timeline: 8 s empty, then 64 s of the robot alone on 4 loops covering the room | `TIMELINES["robot_survey"]`, `survey_routes()` |

Ray-tracing settings:

* up to 3 interactions and 50,000 rays;
* line of sight, specular reflection and refraction (no diffuse scattering);
* ITU material models for every surface;
* geometry updated every 0.5 s, with the movers' velocities producing Doppler within each segment.

**Not modelled:**

* human gait and limb motion, breathing, people sitting or lying still;
* robot motor or electromagnetic interference;
* more than one person at a time;
* ESP32 hardware effects (automatic gain control, packet loss, timing jitter).

The simulated "human" is a rigid box. Section 8 explains why that matters.

### Rooms

| Room | Description | Use | Files |
|---|---|---|---|
| Room A | 10.5 × 7.5 m, plasterboard, concrete partition, **1 receiver** | training | `datasets/robot_test/transfer_development/` |
| 24 procedural rooms | random 5–11 × 5–10 m; walls of plasterboard, brick, concrete, wood or chipboard; 0–3 obstacles; random Tx/Rx on the walls at 0.8–1.8 m height | training. Layouts 6, 12, 18 and 24 are used only for early stopping, thresholds and design choices | `datasets/robot_test/random_rooms/` (2 recordings each) |
| 4 held-out procedural rooms | same generator, layouts 101–104 | **test only** | `datasets/robot_test/heldout_rooms/` |
| Room B | 7.0 × 9.0 m, brick, partition, metal cabinet | **test only** | `datasets/robot_test/new_room/test_seed_251.npz` |
| Room C | 9.0 × 6.5 m, concrete, partition, shelf | **test only** | `datasets/robot_test/room_c/test_seed_{317,331}.npz` |
| Robot setup drives | for the validation rooms and every test room | calibration step 2 | `datasets/robot_test/robot_surveys/` |
| Measured 3DO (real ESP32, 1 link) | lab room | days 1–2 training, **day 3 test** | `D:\...\3DO\3DO\3DO\d1,d2,d3` |

Each training recording plays 16 s blocks: empty → human → robot → human → human + robot
→ robot → empty. Test recordings play empty → human → robot → human + robot → empty; Room C
plays empty → human → robot → human → empty.

Two guards keep the tests honest. The trainers refuse paths containing `new_room`,
`room_c`, `heldout_rooms` or `robot_surveys`. The benchmark refuses a test room whose
geometry equals a training room.

---

## 3. What happens every 0.25 s (the runtime pipeline)

```
ESP32 CSI (100 Hz, 52 subcarriers, 4 receivers)         LiDAR SLAM: map + robot pose
        |                                                       |
        v                                                       |
 last 4 s = 400 packets per receiver  <------------------------+
        |                           |                           |
        | Rx 0                      | all receivers             | all receivers + map
        v                           v  + robot pose per link    v
 (a) 3DO presence net --p1--> (c) fusion <--p2-- (b) multi-link detector      (d) cell scorer -> heatmap
                                   |                                               |
                                belief b ------- b >= 0.5 ? -----------------> (e) grid tracker
                                   |                                               |
                          "Human (final)" curve                          1 m cells, best + 2 runners-up
```

* **Step and window:** `HOP = 25` packets (0.25 s) and `HISTORY = 400` packets (4 s).
* **Code:** `Pipeline.step()` and `Pipeline.frames()` in `simulation/robot_testing/evaluate_new_room.py`.
* **Speed:** one step takes **71 ms** at the 95th percentile on a laptop CPU, without drawing.
  That is within the 250 ms budget. It is slower than before (13 ms) because features are now
  computed for 4 links.

**Why the first output appears at 12 s:** 8 s of live calibration, then one full 4 s window.
With a saved calibration file, the first output appears at 4 s (section 6).

---

## 4. The models

### (a) 3DO presence network: `models/train_presence_3do.py` → `slam_out/3do_presence.pt`

* **Trained on:** measured 3DO ESP32 data, day 1 train split. Threshold **0.658**, chosen on day-1 validation.
* **Input:** 11 scale-free features of the Rx 0 window:
  * log power in 6 bands from an FFT over time: 0.2–0.5 Hz (breathing), 0.5–1.2, 1.2–3 (gait),
    3–8, 8–15 and 20–45 Hz (motor);
  * log temporal spread and log packet-to-packet change;
  * mean and RMS deviation from the empty-room subcarrier shape;
  * the 20–45 Hz peak share ("motor concentration").

  The median of the empty calibration windows is subtracted from all of them.
* **Network:** MLP 11 → 128 → 64 → 2 (SiLU).
* **Output:** p1.
* **Behaviour:** it fires on *any* motion, including the robot (the blue curve stays high during
  robot-only periods). It is kept because it is the only model trained purely on real ESP32
  data. The fusion step makes the robot-aware detector able to veto it.

### (b) Multi-link robot-aware detector: `models/domain_presence.py` → `slam_out/domain_presence_pose_erm.pt`

**Why every receiver.**

* From a single link, a small metal robot close to the link disturbs the CSI about as much as a
  person farther away. The previous version read only Rx 0 and called 40% of robot-only windows
  human.
* With all 4 receivers and the robot's pose, the model can check whether the *pattern* of
  disturbance across links is what the robot alone would cause, i.e. the links near the robot.
  Disturbed links far from the robot point to a person.
* On the validation rooms, at a fixed 95% human recall, robot-only false alarms were:

  | Input | Robot-only called human |
  |---|---:|
  | Rx 0 + pose | 41% |
  | 4 links, no pose | 12% |
  | 4 links + pose | **3%** |

**Inputs per link k.**

* **81 CSI features** (`extract()`), all relative to that link's empty reference (amplitude ÷ empty
  amplitude − 1):
  * for the last 1, 2 and 4 s (17 each): 10/50/90% quantiles of the common change; mean and absolute
    shift in 4 subcarrier groups; log spread in 4 groups; log step change at 0.1 s and at packet level;
  * a Butterworth band bank over the same 6 bands, for the common and the frequency-selective
    change: 12 values;
  * order-free motion quantiles across subcarriers: 18 values;
  * minus the median of the empty calibration windows.
* **10 robot-pose features relative to link k** (`robot_pose_features()`):
  * fraction of the window the robot was present;
  * mean and minimum distance across that link;
  * mean and minimum Fresnel index √(excess path / λ);
  * mean speed;
  * minimum distance to that link's Tx or Rx;
  * across-distance, Fresnel index and presence over the last second.

  Without a robot, these take a fixed "no robot" value.

**Network: Deep Sets over receivers.**

* A shared per-link encoder φ: 91 → 64 → 64 (ReLU).
* Pooling over the available links: [mean, max] → 128 → 32 → BatchNorm → ReLU → empty / human / robot-only.
* Swapping receivers gives the same result, and it works with 1–4 receivers (`--links N`).
* **Ensemble:** 5 networks (seeds 17–21) with their probabilities averaged → p2 = P(human).

**Training.**

* **Data:**
  * Room A (1 link) and 20 procedural rooms (4 links), windows every 0.5 s;
  * 3DO day 1 (train split) and day 2 (1 link, no robot), windows every 2 s;
  * the domain head has 27 outputs, one per room and per 3DO day.
* **Receiver dropout:** each receiver is kept with probability 0.7, and at least one always remains.
* **Sampling:** every (domain, class) cell is equally likely.
* **Loss and optimizer:**
  * cross-entropy with label smoothing 0.05 and input noise 0.08;
  * AdamW (lr 2e-3, weight decay 0.02), cosine schedule, 60 epochs;
  * the best epoch on validation is kept.
* **Threshold:** **0.796** (`pose_erm`). It minimizes the average of two class-balanced errors:
  on the held-out source rooms and on 3DO day-1 validation.

**Variants kept for comparison.**

* `domain_presence_erm.pt`: no pose.
* `domain_presence[_pose].pt`: with a class-conditional room-adversarial head (gradient reversal).
* Optional DATTA-style test-time adaptation (`adapt=True`): BatchNorm affine parameters are aligned
  to the training latent statistics, with 1% stochastic restore. It is off by default because it
  gave no reliable gain.

### (c) Fusion → "Human (final)": `PresenceFilter` in `models/transfer_room_detector.py`

No learned weights. Each step:

1. Evidence per model: e_i = logit(p_i) − logit(threshold_i), where logit(p) = ln(p / (1 − p)).
   A score at its threshold contributes 0.
2. e = **min** over the models: both must agree. This is how (b) vetoes the robot that (a) reacts to.
3. Prediction: prior = 0.95 · b + 0.05 · (1 − b), clipped to [0.001, 0.999]. The 0.95 is the
   chance of staying in the same state over 0.25 s.
4. Update: b ← sigmoid(logit(prior) + e). A human is shown when **b ≥ 0.5**.

This is a two-state forward filter. It reacts within about 0.75 s of a person entering, and it
lags the detectors for one or two steps because each step adds at most the weakest evidence.

### (d) Multi-link localizer: `models/domain_localizer.py` → `slam_out/domain_localizer.pt`

* **Grid:** 0.5 m cells, including partial cells at the far walls. Cells inside obstacles from the
  map are excluded.
* **Per-link CSI features (44):** the last 2 s are split into eight 0.25 s blocks of
  log(amplitude / empty amplitude).
  * Per block: mean absolute value, RMS, spread across subcarriers, and change from the previous block.
  * Per quarter of the band: mean, minimum (shadowing, when a body is on the direct path) and spread.
* **Per-link cell geometry (13):**
  * position along the link and distance across it;
  * distance to Tx and to Rx_k;
  * excess path length, Fresnel index and log excess;
  * wall and obstacle clearance;
  * whether an obstacle blocks the cell–Tx or cell–Rx line.
* **Product of experts:** logit(cell) = Σ_k f(link k, cell), followed by a softmax over the free
  cells. One shared scorer f serves every link and room. Each link contributes a band of likely
  cells, and summing the logits intersects the bands.
* **Training:**
  * human windows, including those with the robot present, with every walk also played backwards;
  * target: a Gaussian with σ = 0.6 m around the true position;
  * a random subset of 1 to K receivers in each batch;
  * AdamW 2e-3, 25 epochs, keeping the best epoch on the held-out source rooms.

### (e) Grid tracker: `GridTracker` in `models/transfer_room_localizer.py`

* **Each step:** predict with a Gaussian motion blur (σ = 0.5 m per 0.25 s), then multiply by the
  heatmap. Both settings were tuned on held-out source rooms (`tune_tracker`).
* **Reset:** after 2 s of b < 0.5, the track resets to uniform over the free cells.
* **Display:** the belief is pooled into 1 m (or 2 m) cells. The viewer draws the best cell (solid)
  and the 2nd and 3rd cells (dashed).

---

## 5. What the screen shows

| On screen | What it is | How to read it |
|---|---|---|
| Title | room · pipeline · number of receivers · calibration source and its motion check | `calibration live OK` means the 8 s reference passed the check |
| Dotted purple lines | The Tx→Rx links the models read | A robot close to a line disturbs that link |
| **3DO presence network** (blue) | p1 from (a) | Above 0.658 it votes "human". Reacts to the robot, by design vetoed by (b) |
| **Multi-room detector** (orange) | p2 from (b), 5-network average | Above 0.796 it votes "human" |
| **Human (final)** (green) | Filter belief b from (c) | **Not a validated probability**: computed as if the votes were exact likelihood ratios, and never checked against outcome frequencies. Decision threshold 0.5 |
| Heatmap and boxes | Tracker belief per 1 m cell; best cell (solid), runners-up (dashed); "Cell mass x% (top 3: y%)" | Over the unseen rooms the true cell receives **7.9%** of the mass on average, and the best cell is right **10.6%** of the time. "Cell mass 37%" overstates confidence; "top 3" is the more honest summary |

---

## 6. Calibration: kept in the pipeline, and how it works in real life

Every model measures CSI **relative to this room when empty**:

* the per-link background amplitude and the median empty feature vectors;
* the 3DO network's empty shape;
* the localizer's per-link empty spectrum.

Without this reference, a room's static multipath would look like a person.

### Step 1: empty-room calibration (always)

* **Live (default in the viewer and benchmark):** the first 8 s are recorded with the room empty,
  and detection starts at 12 s.
  * Real life: start the system after LiDAR confirms the room is empty (no moving clusters or legs)
    and the robot is parked away from the links.
* **Saved file (recommended for deployment):** calibrate once per setup.
  * Save: `python -m models.room_calibration --data <capture.npz> --out calibration/<room>.npz`.
  * Load at every start-up with `--calibration calibration/<room>.npz`. Detection then starts after
    the 4 s buffer, and the room need not be empty at start-up.
  * Loading checks that the Tx, Rx and room geometry match within 5 cm.
* **Motion check (new, works without labels, as on hardware):** `calibration_motion()` compares the
  spread of 1 s averages of the log amplitude with what packet noise alone predicts.
  * An empty, still room gives about 1 whatever the radio's noise level. In simulation: empty
    0.86–0.94, a walking person ≥ 6.8, a driving robot 1.1–10.
  * Above **2.0**, saving is refused ("Something moved during calibration") and the viewer title says
    `MOTION - recalibrate`. Every test recording passed (0.87–0.94); an 8 s span with a person
    scored 35.95 and was refused.
* **When to recalibrate:**
  * a Tx or Rx moves;
  * furniture near the links moves;
  * the firmware or gain settings change;
  * evidence of drift during known-empty periods.

  Never update the reference automatically while the system merely *thinks* the room is empty,
  because a motionless person would then become "empty". Do it only when LiDAR confirms.

### Step 2: robot-survey calibration (optional, recommended)

* **What happens in the room:**
  * the robot drives around the empty room for about 60 s (its LiDAR mapping run);
  * the ESP32s record CSI throughout;
  * every window is labelled for free: no person (verified empty) and the exact robot pose.
* **What is adapted:** `models/robot_survey_calibration.py` adapts only the detector's pooled latent
  and output layers.
  * The per-link encoders stay frozen; lr 3e-4, 8 epochs.
  * The survey windows are mixed with a stored rehearsal set of labelled source-room windows
    (`slam_out/domain_presence_pose_rehearsal.npz`), in which human examples weigh 4×.
  * It takes about 20 s on a laptop CPU.
* **How the settings were chosen:** these were the strongest settings that kept human recall on the
  validation rooms at or above the uncalibrated value (97.5% against 97.2%). Stronger settings
  removed every robot false alarm but cost 2–3 points of human recall.
* **Commands:**
  * `python -m models.robot_survey_calibration --survey <drive.npz> --out calibration/<room>_detector.pt`;
  * in the benchmark or viewer, pipeline `pose_erm_survey` (the survey is found automatically for
    the simulated rooms, or given with `--robot-survey`).

### Calibrations tested and rejected, with numbers

All of these were measured on the validation rooms, 1 m cells, single frame. The zero-shot
baseline is 13.4% top-1 / 30.8% top-3.

| Idea | Result | Decision |
|---|---|---|
| Fine-tune the localizer on the robot drive (robot as a known-position mover) | 12.9% / 29.1% | rejected. A 37 cm metal box is not a stand-in for a person |
| Fine-tune the localizer on a 64 s LiDAR-labelled human walk (0.1 m label noise) | 12.5% / 31.3% | rejected |
| Room-specific fingerprint model from that walk | 14.3% / 32.7% (+30 to −10 points between rooms) | rejected: unreliable |
| Generic + fingerprint combined | 15.3% / 32.2% | rejected: small and unreliable |
| Ignore links the robot is within 0.5–1.5 m of | human + robot recall 91.5% → 64–85%; test robot false alarms barely changed | rejected |
| Full-network robot-survey fine-tune | robot false alarms → 0%, but human recall 97% → 89% | replaced by the gentle version above |

---

## 7. Results

### 7.1 Unseen simulated rooms

There are 7 recordings from 6 layouts no model trained on, with 4 receivers and live calibration.
Windows are 4 s, scored every 0.25 s, and only windows lying entirely in one state count.
Output: `slam_out/unseen_rooms/`.

| Pipeline | Human recall | F1 | Robot-only called human | Empty called human | Human+robot recall | Top-1 cell (1 m) | Top-3 cell (1 m) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `room_a_frozen` (original zero-shot system) | 89.2% | 0.811 | 61.5% | 0.0% | 84.9% | 6.7% | 15.5% |
| previous `pose_erm` (Rx 0 detector) | 100% | 0.909 | 39.9% | 0.0% | 100% | 10.6% | 25.2% |
| `erm` (4 links, no pose) | 100% | 0.966 | 14.3% | 0.0% | 100% | 10.6% | 25.2% |
| `adversarial` | 100% | 0.955 | 18.7% | 0.0% | 100% | 10.6% | 25.2% |
| `erm_tta` / `adversarial_tta` / `adversarial_datta` | 100% | 0.956–0.972 | 11.4–18.4% | 0.0% | 100% | 10.6% | 25.2% |
| **`pose_erm`** (4 links + pose, zero-shot) | **100%** | **0.977** | **9.6%** | 0.0% | **100%** | 10.6% | 25.2% |
| `pose_erm_tta` | 100% | 0.978 | 9.0% | 0.0% | 100% | 10.6% | 25.2% |
| `pose_adversarial` | 100% | 0.982 | 7.3% | 0.0% | 100% | 10.6% | 25.2% |
| **`pose_erm_survey`** (+ robot-survey calibration) | 99.3% | **0.988** | **3.2%** | 0.0% | 98.0% | 10.6% | 25.2% |

* A random guess over free 1 m cells gets 1.6% top-1 and 4.7% top-3.
* The same `pose_erm` model given only Rx 0 (`--links 1`) calls **23.9%** of robot-only windows human.
* `pose_erm` per room (robot-only called human):

  | Room | Zero-shot | With robot survey |
  |---|---:|---:|
  | Room B | 0% | 0% |
  | Room C 331 (your screenshot) | **0%** (was 73.5%) | 0% |
  | Held-out 104 | 0% | 0% |
  | Held-out 101 | 4.1% | 0% |
  | Held-out 103 | 4.1% (was 77.6%) | 0% |
  | Held-out 102 | 28.6% | 0%, but recall 94.9% |
  | Room C 317 | 30.6% | 22.4% |

  The remaining errors happen when the robot drives within about 0.5 m of one particular link.
* **Stream metrics** (`pose_erm`):
  * no human entry missed;
  * median entry-to-detection 0.75 s (after the window fills);
  * 3.78 false-alarm episodes per negative minute.
* **Saved calibration** (Room C file from recording 317, used on recording 331):
  * human recall 100%, 0% robot-only false alarms with `pose_erm_survey`;
  * the 98 extra empty windows (from t = 4 s) gave no false alarms.

### 7.2 Localization

| Setting (`pose_erm`, unseen rooms, tracked) | Top-1 | Top-3 |
|---|---:|---:|
| 1 m cells, 1 receiver | 5.4% | 12.7% |
| 1 m cells, 4 receivers | **10.6%** | **25.2%** |
| 2 m cells, 4 receivers | **25.9%** | **60.6%** |
| random guess, 1 m / 2 m | 1.6% / 5.3% | 4.7% / 15.8% |

The localizer is no better on its own training rooms (12.5% / 37.0%) than on held-out rooms
(13.4% / 30.8%). So it isn't overfitting: the input carries little more position information.
Within one link, disturbance falls only weakly with distance (Spearman about −0.35, because
multipath dominates).

The architecture changes tested all stayed within noise, at 15–16% top-1 and 31–34% top-3:

* a summary of all links given to each link's scorer;
* a 4 s context;
* robot-pose inputs (which slightly hurt).

### 7.3 Measured ESP32 data: 3DO day 3

This follows DATTA's protocol: train on days 1–2, test on day 3. There are 22,512 windows and
1 link. Output: `slam_out/domain_presence_3do_day3.json`.

| Detector | F1 | Recall | Empty called human | Lying detected |
|---|---:|---:|---:|---:|
| interrupted earlier version | 0.931 | 88.6% | 3.7% | 53.0% |
| previous `pose_erm` | 0.988 | 98.4% | 1.6% | 93.4% |
| **new `pose_erm`** (multi-link design, 1 link here) | **0.996** | 99.8% | 1.0% | 99.1% |
| new `erm` | 0.997 | 99.6% | 0.5% | 98.7% |
| new `adversarial_datta` | 0.975 | 95.4% | 0.6% | 81.3% |

### 7.4 What the results say

1. **Using every receiver plus the robot's SLAM pose solved most of the robot problem.**
   Robot-only false alarms fell 61.5% → 39.9% (previous) → **9.6%** zero-shot, and **3.2%**
   with the robot-survey calibration. Human recall stayed at 99–100%.
2. **Calibration adds value only where it measurably helps.** The empty-room calibration is
   essential and now motion-checked. Robot-survey calibration helps the detector. Neither a robot
   drive nor a human walk helped localization, so the pipeline doesn't ask for them.
3. **Localization stays coarse.** With 4 amplitude-only links, expect the right 2 m zone in the
   top 3 about 60% of the time, and the exact 1 m cell 10% of the time. The display shows that
   uncertainty.
4. **Adversarial training and test-time adaptation give no consistent gain.** They are kept only
   as comparison rows.

---

## 8. Limitations and next steps

| Limitation | Next step |
|---|---|
| Simulated human = rigid box with no gait or breathing; real separation is unmeasured | Record ESP32 CSI with the real robot and people; articulated human model in simulation |
| Remaining robot false alarms when the robot drives right next to one link | Longer survey drives along each link; avoid mounting links where the robot routinely drives |
| Amplitude-only CSI from 4 single-antenna ESP32s caps localization | More receivers (each doubling helped), boards that expose two antennas for phase differences, or zone-level output |
| Probabilities not checked against outcomes | Reliability diagrams on hardware recordings; temperature scaling |
| No live ESP32 or SLAM ingestion yet | Serial/UDP CSI logger writing `[T, K, 52]` with timestamps; robot pose from the SLAM topic aligned by timestamp; same calibration file format |

---

## 9. Code map

| File | Role |
|---|---|
| `simulation/robot_testing/sionna_new_room_experiment.py` | Sionna scenes (Rooms B, C, procedural); 4 receivers; timelines `train`, `test`, `single`, `robot_survey`, `human_walk` |
| `simulation/generate_room_suite.py` | Renders everything; `--robot-surveys`, `--human-walks`, `--receivers`, `--force` |
| `models/domain_presence.py` | Multi-link Deep Sets detector, robot-pose features, ensemble training, adversarial and adaptation options, `DomainPresence` |
| `models/domain_localizer.py` | Multi-link cell scorer, tracker tuning, `DomainLocalizer` |
| `models/room_calibration.py` | Empty-room calibration files, geometry check, **motion check** |
| `models/robot_survey_calibration.py` | Robot-survey calibration: rehearsal set, last-layers adaptation, cached room checkpoints |
| `models/train_presence_3do.py` | 3DO presence network (a) |
| `models/transfer_room_detector.py` | Feature bank, `PresenceFilter` fusion, metric helpers |
| `models/transfer_room_localizer.py` | `GridTracker`, `FloorGrid` |
| `models/evaluate_domain_presence_3do.py` | 3DO day-3 evaluation |
| `simulation/robot_testing/evaluate_new_room.py` | `Recording` (links, calibration, motion check), `Pipeline` (glues a–e together), `score()`, `replay()` viewer |
| `simulation/robot_testing/evaluate_unseen_rooms.py` | Benchmark of all pipelines; `--gui`, `--links`, `--calibration`, `--robot-survey` |
| `scripts/run_unseen_room_pipeline.ps1` | One-command run |

**From recording to screen:**

1. `Recording(path)` loads every receiver's CSI, the truth tracks, the geometry and obstacles. It
   takes the empty reference from the first 8 s (or `use_calibration(file)`) and runs the motion check.
2. `build(name, rec)` creates a `Pipeline` with:
   * the 3DO network (Rx 0);
   * `DomainPresence(checkpoint, empty CSI of all receivers, geometry, receivers)`. For
     `pose_erm_survey` the checkpoint is first adapted with the room's survey and cached in
     `slam_out/room_calibrated/`;
   * `DomainLocalizer(checkpoint, empty CSI of all receivers, Tx, receivers, room, obstacles)`.
3. Every 0.25 s `Pipeline.step()`:
   1. scores p1 on Rx 0;
   2. scores p2 on all receivers plus the robot pose per link;
   3. fuses them into b;
   4. updates the localizer and tracker.
4. `replay()` draws it; `score()` computes the metrics.

---

## 10. Commands (PowerShell, project root)

```powershell
# Everything: render -> train -> benchmark -> 3DO check -> save calibration -> viewer (live calibration)
powershell -ExecutionPolicy Bypass -File .\scripts\run_unseen_room_pipeline.ps1 -Gui

# Viewer, your Room C recording, zero-shot, live 8 s calibration
python -m simulation.robot_testing.evaluate_unseen_rooms --gui --pipeline pose_erm --data datasets/robot_test/room_c/test_seed_331.npz --speed 4 --grid-cell-m 1

# Same with robot-survey calibration (calibration step 2)
python -m simulation.robot_testing.evaluate_unseen_rooms --gui --pipeline pose_erm_survey --data datasets/robot_test/room_c/test_seed_317.npz --speed 4 --grid-cell-m 1

# Deployment-style start: saved empty-room calibration, no 8 s wait
python -m simulation.robot_testing.evaluate_unseen_rooms --gui --pipeline pose_erm_survey --data datasets/robot_test/room_c/test_seed_331.npz --calibration calibration/room_c.npz

# 2 m zones (more reliable localization), or only 1 receiver for comparison
python -m simulation.robot_testing.evaluate_unseen_rooms --gui --pipeline pose_erm --data datasets/robot_test/room_c/test_seed_331.npz --grid-cell-m 2
python -m simulation.robot_testing.evaluate_unseen_rooms --gui --pipeline pose_erm --data datasets/robot_test/room_c/test_seed_331.npz --links 1
```

| Step | Command |
|---|---|
| Render the training and test suite | `python -m simulation.generate_room_suite` |
| Render the robot setup drives | `python -m simulation.generate_room_suite --robot-surveys` |
| Train detectors | `python -m models.domain_presence` and `python -m models.domain_presence --robot-pose` |
| Train localizer | `python -m models.domain_localizer` |
| Benchmark | `python -m simulation.robot_testing.evaluate_unseen_rooms` |
| 3DO day 3 | `python -m models.evaluate_domain_presence_3do` |
| Save the empty-room calibration | `python -m models.room_calibration --data <recording.npz> --out calibration/<room>.npz` |
| Robot-survey calibration | `python -m models.robot_survey_calibration --survey <drive.npz> --out calibration/<room>_detector.pt` |
