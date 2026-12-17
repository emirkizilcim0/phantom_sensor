# Physics-inspired, AI-only Wi-Fi sensing for Kiroshi Optics — research report

13 December 2026. Status: **design and diagnostics complete; three experiments still running** (marked *PENDING*).
Nothing was installed, no checkpoint overwritten, no new training campaign started.

## 0. The rule used in this report

Your requirement separates *where* physics may appear. Every proposal below is classified as:

| Class | Physics appears as… | Status under your rule |
|---|---|---|
| P1 | the **simulator** (ray tracing, ESP32 impairment model) that generates training data | permitted (stated) |
| P2 | an **architectural inductive bias**: which inputs, which layer types (temporal convolutions, attention between subcarriers, pose embeddings), with **all** parameters learned and no formula that computes the answer | permitted |
| P3 | a **training-time loss / regulariser** (for example "positions of one person cannot jump 3 m in 1 s") | probably permitted ("training losses"), **ask the professor** |
| P4 | an **auxiliary label computed from ground-truth geometry** (detour from the Tx–Rx link, distance to the robot) | **needs professor approval**; a position-label-only alternative is given for each |
| P5 | a **mathematical teacher** producing pseudo-labels or decisions for a student | **forbidden** |
| P6 | an **explicit physics/maths inference layer**, including a formula whose constants were turned into `nn.Parameter` | **forbidden** |

## 1. Audit of the existing project under this rule

The audit matters more than any new architecture: several existing parts are P4–P6.

| Component | What it does | Class | Action |
|---|---|---|---|
| DR-SPAAM detector, scan cleaner, Wi-Fi presence output, presence / localization ConvGRU nets, fusion net | learned | P2 | compliant |
| Wi-Fi network's **detour head** (`csi_presence_free.py`, target \|Tx−p\|+\|p−Rx\|−\|Tx−Rx\| from ground truth); its output is one of the 9 features passed on | geometry-derived auxiliary label | **P4** | ask; alternative: drop the head, or predict the person's position in the robot frame directly from position labels |
| `detour_plane` input of the tracking nets (`tracking_common.py`): exp(−detour/2 m) per map cell from the **known** Tx and robot poses | a fixed geometric encoding of known positions; decides nothing | P2/P4 borderline | ask; alternative: give the nets the Tx and robot positions as coordinate channels and let them learn the relation |
| v3/v5e **fixed Butterworth bands** (0.3–1.2, 1.2–3, 3–12, 15–45 Hz) and fixed spectrum bins | hand-chosen frequency bands (preprocessing, not a decision) | borderline | replace with a **learned filterbank** (section 3E), which also recovers the information they discard (section 2) |
| Installed dynamic funnel (`models/funnel.py`) | quantiles of the localization network's heatmap (presentation of a network output) | P2/P6 borderline | ask; learned alternative: a network head that predicts the region directly, trained on ground-truth positions with a coverage loss |
| Funnel v2 Wi-Fi weighting (`wifi_weight`, measured catch-rate map) | measured probability map | **P6** | not installed (also failed its rule) — keep out |
| Listening policy teacher (`listening_policy.py` measured-IG, `stop_policy.py` planner teacher) | Bayesian belief update + information gain → labels for a student | **P5** | usable only as an **evaluation baseline**; compliant alternative: train the stop network from **rendered outcomes** (label = the stop where the simulated Wi-Fi actually detected the person) or by reinforcement learning with that reward |
| Three-state thresholds (`three_state.py`) | thresholds on a network probability chosen on validation | borderline | alternative: a learned 3-class / selective-prediction head |
| ID linker (2 m nearest-pair linking) | bookkeeping of identities | borderline (not sensing) | ask |
| Online-map features in `side_feasibility*.py` | diagnostics only | — | not deployed |

## 2. What the current Wi-Fi models discard — measured, not assumed

| Discarded information | Measurement (real 3DO / HALOC unless noted) | Useful for |
|---|---|---|
| Breathing below 0.3 Hz — **corrected 13 Dec**: the v5e spectrum branch does include 0.25 Hz; 31 % of a still person's extra 0.1–1.2 Hz *power* lies at 0.1–0.3 Hz (`discarded_info.json`), but it carries little *information*: hidden still people AUC 0.721 (10 s, ≥ 0.3 Hz) vs 0.725 (10 s incl. 0.1–0.3 Hz); the longer observation matters more (0.698 → 0.725), all within noise (`lowfreq_availability.json`) | presence, marginal |
| Phase / raw I/Q | per-packet common phase is random (0.9–2.4 rad std); the widely-separated relative-phase breathing signal is **83 % (median R²) linearly predictable from amplitude**; for presence (train day 1, test days 2–3) amplitude AUC 0.996–0.997 vs +0.001–0.002 with phase (`audit.json`) | little beyond amplitude so far |
| Second channel estimate (HT-LTF, 56 subcarriers, same −32…31 order) | averaging with L-LTF: still/empty separation ×18.6 → ×16.2, detection unchanged (96.9 %) | **no gain** (negative result) |
| Absolute amplitude level | the ESP32 gain control holds \|I/Q\| at ≈13 in every recording; level varies < 1 % between windows | nothing (destroyed by hardware) |
| RSSI | constant in empty rooms (2–114 changes per recording), 600–1350 changes with a person | presence (weak cue); not tested for position |
| Wi-Fi → tracking nets bottleneck (10 numbers per window) | 260 hand-made features from the same stop carried **no** side information either (left/right test: Wi-Fi alone 52 %) | not the limiting factor for direction |

Single-stop **spatial** information: one Wi-Fi link does not tell left from right (52 %, chance); with the robot's online map 78 %, and adding Wi-Fi does not help (−4.7 points, interval −7.7…−1.9). The upper bound for three stops with *true* distances is +9.7 points over the map (`slam_out/feasibility/`).

## 3. Proposals — physics idea → learnable architecture

For each: physical information exploited · why the current model misses it · observable with our hardware? · learned parameters · supervision · data · generalisation · cost · **smallest disproof experiment** · class.

### A. Learned cross-subcarrier relationship network
* **Physics:** CSI ratios / conjugate products between subcarriers cancel the common phase offset and recover breathing (FarSense, SA-WiSense); complex-valued convolution (SLNet).
* **Missing today:** the network sees amplitude only.
* **Observable:** for breathing yes; spatially unproven. 83 % redundancy with amplitude (section 2).
* **Learned:** token embeddings of each subcarrier's raw I/Q series, per-observation subcarrier gates, attention between subcarriers (`models/complex_csi_net.py`, models B/C/D/E). Supervision: positions / presence only. Class P2.
* **Disproof (DONE, `verdict_localization.txt`): FAIL / INCONCLUSIVE — complex CSI adds no measurable spatial information on real data.** HALOC (6 held-out walks): amplitude 2.36 m, raw I/Q 4.7–5.8 m (chance, worse than amplitude in 6/6), amplitude + I/Q 2.45 m (region accuracy −6.7 points, interval below 0). 3DO (other days): no representation, amplitude included, beats guessing the room centre (1.07 m). HALOC is additionally confounded by time (each recording is one forward walk), so even the amplitude number is not evidence of localization.

### B. Spatial-evidence network with position-only supervision
* **Physics:** a person changes the channel most near the Tx–Rx link (Fresnel zones); detour encodes that.
* **Compliant version:** predict a heatmap of the person's position in the **robot frame** from CSI + online map + robot/Tx coordinates, trained only on ground-truth positions. Detour/distance auxiliary heads = P4 (ask).
* **Observable:** one stop: no side information (section 2). Distance from one stop: weak (1.98 m error vs 2.86 m baseline).
* **Disproof:** already done for one stop (fail). Multi-stop: see D.

### C. Adaptive neural fusion with learned reliability
* **Physics:** observation quality varies (gain steps, packet loss, devices, distance from the link).
* **Learned:** a reliability head + learned gates over amplitude / phase / subcarriers / channels; trained with a correctness target (P2). Already in the two-window candidate (reliability head) and the multi-frequency net (learned channel weighting).
* **Disproof:** three-state evaluation "with reliability" vs "P only" at equal coverage. *PENDING* (runs after the two-window training).

### D. Learned multi-stop localization (single moving receiver)
* **Physics:** several links from different receiver positions intersect (ellipse intersection / trilateration) — **replaced** by a learned set model: shared per-stop encoder + robot-pose embedding in a route frame + attention across stops (`spatial_feasibility.py` configs E/G, `complex_csi_study.py` configs 6–9), or the existing ConvGRU map memory.
* **Prerequisite:** each stop must carry distance information. Measured ceiling: true detours from 3 stops +9.7 points; Wi-Fi's own distance estimate is far from true.
* **Disproof:** the controlled matched experiment (person behind a wall, never seen, left/right mirrored, equal time). *PENDING*: pilot render finished 9/12 rooms, restarted; the sealed final test runs once afterwards.
* Literature: mobile-receiver Wi-Fi sensing is still emerging (CornerSense 2025 detects people around corners from a robot; it also reports that robot motion near corners causes false alarms — relevant to us).

### E. Learnable temporal and frequency processing (**strongest evidence so far**)
* **Physics:** walking (1–3 Hz gait, Doppler), breathing (0.15–0.5 Hz), devices (narrow lines 15–45 Hz).
* **Missing today (corrected):** the 4 s window limits resolution and duration, not the band itself; the measured gain from 10 s is small (AUC +0.027 for hidden still people, within noise). The current two-window run is sampler-limited (0.18 % of examples ≥ 9 s); a stratified version is prepared (`slam_out/strict/plan.md`).
* **Learned:** a learnable filterbank (free 1-D convolutions, or SincNet-style filters whose band edges are trainable — P2 as long as the edges are learned, not hand-set), plus a multi-resolution branch (4 s + 10 s; the two-window candidate already has the 10 s branch with learned subcarrier attention).
* **Disproof:** two-window vs v5e averaged over the same 10 s, hidden still people at 5 % false alarms. *PENDING* (training restarted).

### F. Multi-frequency neural sensing
* **Hardware:** the ESP32 (classic) is 2.4 GHz only; channels 1–13 allowed in Türkiye; hopping needs the **transmitter to hop in step** (a laptop AP cannot do this quickly — it would need an ESP32 transmitter, still one Tx); no phase coherence across hops; ~72 MHz total span. Chronos needed ~1 GHz of hopped spectrum and a cooperating client device. **HT40** gives 40 MHz coherently inside one packet and is supported by the ESP32 CSI API.
* **Learned:** shared encoder + learned channel embedding + cross-channel attention + learned reliability (`multifrequency_study.py`, configs A–G with equal packets).
* **Disproof:** 3 channels vs same-channel repeats with equal packets, matched left/right. *PENDING* (queued after the protected pipeline; development rooms only). Prior expectation: low.

## 4. Approaches to reject (and why)

| Approach | Reason |
|---|---|
| Explicit Fresnel-zone, CSI-ratio, ellipse-intersection or trilateration layers, even with learnable constants | P6 — forbidden; and a formula with `nn.Parameter` constants is still the formula |
| Any math teacher → student (old active-sensing planner, measured-IG teacher) | P5 — forbidden; keep only as baselines |
| Widar2.0-style AoA, CoTrack | need receiver antenna arrays (3 antennas) |
| WiRainbow | needs a special frequency-scanning antenna |
| Chronos-style hopped time-of-flight | needs ~1 GHz span and a cooperating device; 2.4 GHz gives ~72 MHz |
| HT-LTF averaging for presence | measured no gain |
| Phase for presence on 3DO | ceiling (AUC 0.996+) and 83 % redundant with amplitude |

## 5. Ranked recommendations (to be confirmed by the pending results)

1. **Presence:** E + C — a learned multi-resolution (4 s + 10 s) network with a learnable filterbank and a reliability head. Evidence: 31 % of the still-person signal is outside today's bands. Decision after the two-window evaluation.
2. **Localization:** the existing learned map + memory (online LiDAR map gives 78 % on side) — **unless** the controlled three-stop experiment passes, in which case D (learned multi-stop set model) is added.
3. **Both combined:** one shared learned Wi-Fi encoder with presence, reliability and (if D passes) multi-stop spatial heads, feeding the existing ConvGRU memory.
4. **Most novel for the capstone:** a single *moving* receiver that learns where to listen and how to combine stops (D + a stop network trained from rendered outcomes instead of a math teacher), trained in simulation with an ESP32 impairment model fitted from real recordings (`slam_out/complex_csi/esp32_impairments.json`).
5. **Highest value, least training:** (a) a **compliance ablation**: retrain the Wi-Fi network without the detour head and the tracking nets without `detour_plane` / with coordinate channels — if accuracy holds, the P4 items disappear without professor approval; (b) the learned-filterbank ablation on the two-window network.

## 6. Pending results (to be filled in)

* Complex vs amplitude localization: HALOC 6 folds, 3DO days 2–3 (`slam_out/complex_csi/loc_*.json`, rules `slam_out/complex_csi/rules.txt`).
* Controlled three-stop spatial test (`slam_out/spatial/`), two-window and three-state (`slam_out/two_window/`, `slam_out/three_state/`), listening policies (`slam_out/listening/` — remember: the measured-IG policy is a P5 teacher, a baseline only).
* Simulated complex-CSI and multi-frequency studies (development rooms only).

## References (verified to exist; preprints marked)
* Shlezinger, Whang, Eldar, Dimakis, *Model-Based Deep Learning*, Proc. IEEE 111(5), 2023 — https://par.nsf.gov/servlets/purl/10424982 ; deep unfolding tutorial (preprint) https://arxiv.org/abs/2512.03768
* Ravanelli & Bengio, *SincNet* (learnable band-pass filters), 2018 — https://arxiv.org/abs/1811.09725
* Yang et al., *SLNet*, NSDI 2023 — https://www.usenix.org/conference/nsdi23/presentation/yang-zheng
* Wang et al., *Human respiration detection with commodity WiFi: do user location and body orientation matter?* (Fresnel model), UbiComp 2016 — https://www.doi.org/10.1145/2971648.2971744
* Zhang et al., *Widar3.0* (body-coordinate velocity profile, cross-domain), MobiSys 2019 — https://ct.cswu.me/papers/mobisys19_widar3_paper.pdf
* Qian et al., *Widar2.0*, MobiSys 2018 — https://ct.cswu.me/papers/mobisys18_widar2.0_paper.pdf
* Vasisht et al., *Chronos*, NSDI 2016 — https://db.usenix.org/conference/nsdi16/technical-sessions/presentation/vasisht
* Zhao et al., *NeRF²* (neural RF radiance fields), MobiCom 2023 — https://arxiv.org/abs/2305.06118
* Yan et al., *Person-in-WiFi 3D*, CVPR 2024 (several receivers) — https://openaccess.thecvf.com/content/CVPR2024/html/Yan_Person-in-WiFi_3D_End-to-End_Multi-Person_3D_Pose_Estimation_with_Wi-Fi_CVPR_2024_paper.html
* CornerSense (Wi-Fi sensing on mobile robots), 2025 — https://zhrrygh.github.io/pdfs/2025%20CornerSense%20Virtual%20Path-augmented%20WiFi%20Sensing%20for%20Human%20Proximity%20Detection%20Around%20Corners%20on%20Mobile%20Robots.pdf
* Preprints: SA-WiSense https://arxiv.org/abs/2507.17623 ; *Same Signal, Different Story* https://arxiv.org/abs/2605.26836 ; CoTrack https://arxiv.org/pdf/2609.34797 ; physics-informed deep SSM https://arxiv.org/pdf/2610.34082 ; WiRainbow (SenSys 2026) https://arxiv.org/abs/2511.20671
* Not found under the given title: "Device-Free Wi-Fi Localization via Deep Learning on Two-Way CSI" (IEEE Access).
