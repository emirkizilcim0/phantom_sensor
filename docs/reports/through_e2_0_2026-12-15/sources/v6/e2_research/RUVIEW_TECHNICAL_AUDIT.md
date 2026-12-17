# RuView technical audit (14 Dec 2026)

**What this is.**
- A source-level reading of the public RuView repository (`ruvnet/RuView`, default branch `main`, last pushed 14 Dec 2026), its Hugging Face pose model, and the papers it relies on.
- Nothing was installed, cloned or executed. Files were read as text through the GitHub API and raw URLs.
- Numbers are the authors' own reports unless stated. I did not reproduce any RuView number: that would need the MM-Fi dataset and GPU training, which this investigation does not authorize.

**Evidence labels**

| label | meaning |
|---|---|
| **M** | measured and reported by RuView |
| **P** | proposed or planned, with no measurement |
| **L** | literature claim |
| **J** | my engineering judgement |

## 1. What RuView actually is

**Size and status**
- RuView is a very large, mostly Rust and JavaScript monorepo: 4,016 files, plus firmware, UI, harnesses and about 590 docs.
- Many of its design records (ADRs) are status "Proposed".

**The pose system** is the Hugging Face model `ruvnet/wifi-densepose-mmfi-pose`:

| property | value |
|---|---|
| input | CSI **amplitude** `[3 antenna pairs × 114 subcarriers × 10 frames]`, about 100 ms at 100 Hz, per-sample standardized (M) |
| tokenization | each frame's 3 × 114 = 342 values form **one token**, linearly projected to 256. Subcarriers are not tokenized individually. |
| temporal model | 10 tokens → 4-layer, 8-head Transformer encoder → temporal attention pooling → MLP → skeleton graph-conv refinement |
| output | 17 COCO keypoints in normalized [0, 1] image coordinates (**body pose in the image plane, not room location**) |
| parameters | 2.32 M (flagship); efficiency sweep from 40 k to 726 k (M) |
| data | MM-Fi (CC BY-NC 4.0): multi-antenna NIC CSI with camera-derived keypoints |
| phase | raw and antenna-differenced phase were tried; the card says they "hurt" (M, no table) |

**Supporting code**
- `v2/crates/wifi-densepose-train/src/geometry.rs` ("MERIDIAN Phase 3", ADR-027):
  - Fourier positional encoding (10 bands) of access-point (AP) coordinates;
  - DeepSets pooling to a 64-dim vector;
  - FiLM layers.
  - The code exists. **No measurement of its effect** appears in any document read (P).
- `v2/crates/wifi-densepose-calibration/src/geometry_embedding.rs` (ADR-152 §2.1.2):
  - a **deterministic, untrained** 32-slot layout featurization: centroid, spreads, pairwise distances, collinearity eigen-ratios and flags;
  - intended to be concatenated with per-room LoRA heads;
  - the file says its current statistical specialists ignore it (P).

## 2. The 82.69% vs 10.6% numbers (verified against the sources, not re-run)

| figure | metric | split | where | status |
|---|---|---|---|---|
| 82.69% | torso-PCK@20, single model | MM-Fi `random_split` (0.8, seed 0), random frames | HF pose card; `docs/benchmarks/mmfi-wifi-sensing-study.md` §1.1 | M (author) |
| 83.59% | same metric, 3-ensemble + test-time augmentation (TTA) | random split | HF card | M |
| 63.7–64% | torso-PCK@20 | official MM-Fi cross-subject split | ADR-150 §3.4, card | M |
| ~11.6% | "leakage-free" cross-subject torso-PCK | protocol not defined in the pages read | ADR-150 §1, ADR-152 | M, protocol unclear |
| **10.6%** | zero-shot **cross-environment** torso-PCK@20 | cross-environment; protocol definition not found | HF card; ADR-150 §3.6 | M, protocol unclear |
| 17.5% | cross-environment "with CORAL" | — | HF card only; method not described | M? |
| 60.1% | cross-environment after **5 labelled samples per person** in the new room (fine-tune) | — | ADR-150 §3.6 | M |
| ~70–75% | cross-environment with 50–1,000 labelled samples | — | mmfi study §3.2 | M |

**Verification**
- The 82.69% → 10.6% gap is real **within RuView's own reporting**.
  - The two figures use different splits: random frames, which leak temporally adjacent frames, versus unseen environments.
  - The mmfi study doc rounds the cross-environment figure to "~10%" and does not contain "10.6"; the card and ADR-150 §3.6 give 10.6%.
- The card's "no unsolved deployment case" depends on **labelled frames in the target room**. That is per-room enrollment, which our constraints forbid.

**Related WiFlow-STD finding**
- RuView's own replication of WiFlow-STD (`benchmarks/wiflow-std/RESULTS.md`) found the shipped checkpoint gave 0.08% PCK@20.
- A repaired retrain gave 96% under a random file split.
- On RuView's own single-room ESP32 data, **no run beat a mean-pose baseline**.
- This is the only ESP32 pose evidence in the repository, and it is negative (M).

**Reading for us (J).** RuView's own data show the problem we face: in-domain random-split accuracy says almost nothing about unseen rooms. Its cross-environment fix is labelled calibration, which is unavailable to us.

## 3. Question-by-question

| question | answer | evidence |
|---|---|---|
| CSI representation | amplitude only, 3 × 114 per frame, 10 frames; per-sample standardization | M |
| individual subcarriers | flattened into one token per frame and linearly projected; no per-subcarrier tokens or embeddings | M |
| temporal information | 10 frame tokens, Transformer self-attention, then attention pooling (the card calls pooling "the biggest lever") | M |
| attention / Transformer | yes, over time only (4 layers, 8 heads); not over subcarriers, antennas or space | M |
| Tx/Rx geometry | **absent** from the shipped pose model. FiLM-on-AP-positions code exists (`geometry.rs`) but is unmeasured. The layout vector is deterministic and unused by current heads. | M / P |
| learning spatial relationships | not addressed; output is image-plane pose | M |
| environmental variation | measured: adversarial domain training (DANN) gave ~0; mixup +0.7 points; per-antenna instance-norm −4.6 points; pose-contrastive pretraining −2.3 points. Labelled per-room LoRA / fine-tune: large gains. | M (ADR-150 §3.2–3.6) |
| self-supervised pretraining | ADR-024 / ADR-070 / ADR-150: contrastive, VICReg and masked CSI. Only measured result is a temporal-triplet proxy (82.3%) on a different 8-dim ESP32 encoder; **no measured downstream pose or localization benefit**. Pose-contrastive pretraining measured **negative** (−2.3). | P / M |
| separating human signal from environment | not implemented; the mmfi study calls CSI "distribution-locked" | M |
| unseen rooms | 10.6% zero-shot; needs labelled target-room samples | M |
| absolute human localization | **not established.** No metre-level localization result anywhere in the sources read. | M (absence) |
| needs multiple antennas / receivers | the pose model needs 3 antenna pairs (MM-Fi NIC); self-supervised plans use 2 ESP32-S3 nodes | M |
| needs camera supervision | yes: keypoint labels for training and for the per-room calibration samples | M |
| needs room-specific calibration | yes, for any usable cross-room accuracy | M |
| implemented vs proposed | pose Transformer, efficiency sweep, LoRA calibration: implemented and measured. Geometry FiLM, domain generalization (ADR-027), self-supervised plans (ADR-070): proposed. | M / P |

## 4. Papers RuView relies on

**PerceptAlign** (arXiv 2601.12252, Jan 2026; ADR-152 says accepted at MobiCom 2026) (L)
- **Hardware.** 1 Tx and 3 Rx, each with 3 antennas; Intel 5300; 57 subcarriers; 810 Hz.
- **Geometry input.** Receiver positions relative to the Tx are encoded with multi-frequency sinusoids (K = 10), passed through an MLP, and **added to every CSI token** before a 6-layer spatio-temporal Transformer.
- **Output.** 3D joints in the world frame.
- **Labels.** Camera-derived (EasyMocap). Calibration with checkerboards per layout takes about 5 minutes.
- **Results (MPJPE).** Cross-layout 170 mm vs about 583 mm for DT-Pose. Ablation without geometry: 687 mm cross-layout.
- **Critique (J):**
  - The no-geometry ablation (279 mm in-domain) is **worse than the DT-Pose baseline** (157 mm). The ablation therefore also changes something else, and the geometry effect is not isolated.
  - Its "unseen" settings are leave-one-out within one 5-scene dataset.
  - It needs fixed receivers with surveyed positions. A moving receiver is not studied.
  - Our summary of its later sections comes from an extracted summary of the HTML. **Check the PDF before citing exact numbers.**

**RePos** (arXiv 2607.02986) (L)
- **Withdrawn by its authors** (v3, 26 Nov 2026). The withdrawal note says the claims are unsupported:
  - test-environment checkpoint selection;
  - a BatchNorm defect that made the root-position branch nearly constant;
  - after fixing both, the method no longer beats a constant mean-pose prediction on unseen environments.
- **It must not be cited as evidence.**
- It is a useful cautionary example of exactly the failure we guard against: selection leakage and a collapsed branch, which match our E1 side head's near-constant output.

**Other relevant primary work (L)**

| work | what it shows | relevance to us |
|---|---|---|
| UNSW masked-autoencoder (MAE) study, arXiv [2511.18792](https://arxiv.org/abs/2511.18792) | MAE pretraining on 1.32 M CSI samples from 14 datasets. Zero-shot cross-domain gains **+2.2 to +15.7 points**, mostly classification; scales roughly log-linearly with data; larger models add little. | Pretraining helps modestly and needs huge heterogeneous data; we have 684 missions. |
| WiFi-JEPA, arXiv [2607.11064](https://arxiv.org/abs/2607.11064) | Self-supervised pose; cross-environment error stays far above same-environment | — |
| Generalizability survey, arXiv [2503.08008](https://arxiv.org/abs/2503.08008) | Taxonomy of domain-generalization techniques | Background |
| CSI-Bench, arXiv [2505.21866](https://arxiv.org/abs/2505.21866) | In-the-wild dataset; large gap between in-distribution and out-of-distribution | — |
| Widar2.0 ([MobiSys'18](https://tns.thss.tsinghua.edu.cn/~qiankun/files/MobiSys18_Widar2.0_paper.pdf)) | Single-link passive tracking | Uses a 3-antenna NIC with **parametric** estimation (angle of arrival, time of flight, Doppler), i.e. formula-based. It tracks a *moving* person's displacement and is not compatible with our AI-only rule or our single-antenna ESP32. |
| FedWiLoc, arXiv [2512.18207](https://arxiv.org/abs/2512.18207) | 0.8–2 m median error across held-out environments | Relies on multi-antenna angle-of-arrival estimation per AP; incompatible hardware. |
| TWPalo ([Computer Communications](https://www.sciencedirect.com/science/article/abs/pii/S0140366419310576)) | Through-wall localization of a *moving* person, 0.9–1.7 m median error | Model-based, needs motion and a multi-antenna setup; not reference-free learned. |

**Summary of the literature (J).** I found no primary result that achieves cross-environment, reference-free localization of a *never-seen* person with **one single-antenna link** using a learned model. Every credible metre-level result needs at least one of:
- multiple antennas or receivers, giving angle of arrival or spatial diversity;
- bandwidth-based time of flight;
- parametric formulas;
- a moving target;
- per-site calibration.

## 5. Transferable techniques, classified

| technique | class | why |
|---|---|---|
| Geometry tokens **added to CSI tokens before temporal/spatial attention** (PerceptAlign) | **2. Applicable after modification** | Our Tx and per-stop Rx poses are known causally. Learned Fourier or MLP embeddings of the route-frame pose are allowed (a learned embedding, not a formula). The evidence (one dataset, a confounded ablation, fixed receivers) supports it only as a hypothesis for us. |
| Deterministic layout featurization (`geometry_embedding.rs`) | 4. Incompatible as written | Handcrafted descriptors (centroid, collinearity eigen-ratios) border on handwritten geometry features; and our layout is one Tx plus three stops, not a node set. |
| FiLM on AP positions (`geometry.rs`, ADR-027) | 5. Unsupported by evidence | Unmeasured in RuView. Our own E1-era FiLM operated on compressed features. |
| Transformer over frame tokens + attention pooling | 2. Applicable after modification | Cheap. Our encoder already pools by attention; frame tokens with per-stop pose tokens is a small change. |
| Per-sample standardization | already done | AM1's dynamic stream is stronger for us: it removed the scene-memorization shortcut. |
| Amplitude-only input | 1. Directly applicable | ESP32 phase is unusable without sanitization; amplitude is what we use. |
| Masked-CSI / contrastive pretraining | 3. Research hypothesis | Literature gains are modest and need large heterogeneous data. RuView's measured pose-contrastive result was negative. It could be tested cheaply on our renders only as an add-on. |
| Domain-adversarial (DANN) | 5. Unsupported | Measured ~0 in RuView; risks removing location information together with the room. |
| Mixup / TTA / ensembles | 2. After modification | Small, measured gains (+0.7 to +0.9 points); fine as polish, not as a fix. |
| Per-room LoRA / labelled calibration | **4. Incompatible** | Requires enrollment in the target room. |
| Camera-supervised keypoints | 4. Incompatible | We need location labels, not pose; we have simulation ground truth. |
| Multi-antenna / multi-node inputs | 4. Incompatible | One single-antenna ESP32 receiver only. |
| Root-relative vs absolute factorization (RePos) | 5. Unsupported | Withdrawn paper. |
| Strict leakage discipline (validation-only selection, leave-environment-out) | 1. Directly applicable | The RePos withdrawal and RuView's random-split headline both show why. We already do this (folds, frozen criteria). |

## 6. Bottom line

1. RuView is a pose-estimation and engineering platform, **not** evidence for reference-free absolute localization.
2. Its own measurements show **collapse across environments without labelled calibration**: 82.69% on a random split, 10.6% zero-shot cross-environment.
3. The one idea worth testing is **early geometry-conditioned tokens** (from PerceptAlign, not from RuView's own results). It is unproven for a moving single-antenna receiver.
4. Our E1.5 result points the same way. The input representation, not attention depth, was decisive for learning a planted cue. A more sophisticated encoder is not indicated by the evidence.

## Sources (read as text)
- Repository and pages:
  - https://github.com/ruvnet/RuView
  - https://huggingface.co/ruvnet/wifi-densepose-mmfi-pose
- Docs (under `docs/`):
  - adr/ADR-152-wifi-pose-sota-2026-intake.md
  - benchmarks/pose-estimation-cog.md
  - benchmarks/mmfi-wifi-sensing-study.md
  - adr/ADR-027-cross-environment-domain-generalization.md
  - adr/ADR-024-contrastive-csi-embedding-model.md
  - adr/ADR-070-self-supervised-pretraining.md
  - adr/ADR-150-rf-foundation-encoder.md
  - huggingface/MODEL_CARD.md
- Code and benchmarks:
  - benchmarks/wiflow-std/RESULTS.md
  - v2/crates/wifi-densepose-train/src/geometry.rs
  - v2/crates/wifi-densepose-calibration/src/geometry_embedding.rs
- Papers:
  - https://arxiv.org/abs/2601.12252
  - https://arxiv.org/abs/2607.02986 (withdrawn)
  - https://arxiv.org/abs/2511.18792
  - https://arxiv.org/abs/2607.11064
  - https://arxiv.org/abs/2503.08008
  - https://arxiv.org/abs/2505.21866
  - https://arxiv.org/abs/2512.18207
  - Widar2.0 (MobiSys 2018)
  - TWPalo (Computer Communications)
