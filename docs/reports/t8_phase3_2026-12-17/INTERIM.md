# Transfer 08 phase 3 · INTERIM status (saved 17 Dec 2026 at PC shutdown) · simulation, development data only
**State:** interim, NOT the final decision report. Two jobs were stopped cleanly at the user's request: the H verification (CPU) and the auxiliary Tx-distance study (GPU). Every completed result is saved in `slam_out/v6_next/transfer_08_phase3/`.
- No fresh or confirmation building was generated or opened.
- Nothing was promoted, the Pygame defaults are untouched, and nothing was committed.
- GPU ledger total: 2,021 s (the original 1,800 s plus 221 s of the user-authorised extension, P3-A4).

Rules and every amendment (P3-A1 to A4): [RULES.md](../../../slam_out/v6_next/transfer_08_phase3/RULES.md). Phase-2 audit amendment: [AMENDMENT](../t8_2026-12-17/AMENDMENT_2026-12-17.md).

## Results so far (16 development buildings, 163 walking missions, single receiver position A; chance 50% unless stated)
| study | key result | verdict |
|---|---|---|
| Phase 0 controls, descriptor learner (`phase0.json`) | A 63.6%; − shuffled +14.8 (+8.5, +20.4); − nuisance +13.4 (+4.7, +22.9); no-person 49.4%; geometry 47.2%; speed-matched 63.8%; heading-matched 66.2%; A − B +1.5 (−5.5, +9.8); no-Tx 57.1%; planted 76.2% | cue real, but the positive control failed (< 80%) |
| Phase 1 probes (`phase1.json`) | Wi-Fi adds nothing over geometry for range, along-link, sector, near/far or approach; perpendicular distance only vs shuffled (0.17 m) | no absolute position information found with descriptors |
| Matched lags, 640 identical pairs (`lags_matched.json`) | now 65.2%; all lags and means 62–69%; only the mean over the last 2 s beats now, +4.1 (+0.3, +8.1), which does not survive multiple-comparison correction | no robust "past position" effect |
| Phase 2 representations (`phase2_small.json`, `phase2_verdict.json`) | **raw-amplitude CNN, 4 s: natural 68.0% (63.2–72.2), planted 81.8%, shuffled 47.7%, no-person 50.7%**; raw 12 s 67.3% (planted 75.1%); multi-resolution 4 s 67.7% (planted 83.6%) | **walking cue PASSES all frozen criteria with the raw CNN 4 s** |
| Direction, descriptor learner (`direction.json`) | left/right of link: full 40.6% vs map + Tx 42.0%, planted 90.9%; left/right of heading, ahead/behind and near robot at chance; quadrant and sector at chance; angle error ~80° | **no directional information** (decisive: planted passed) |
| Direction, raw CNN (`rawloc.json`) | left/right of link: full 37.6% vs map + Tx 40.7%, planted 93.4% | **no left/right information** (decisive) |
| Near/far the Tx, raw CNN (`htx_verify.json`, H only) | full 66.0%; geometry 45.5%, scan 47.7%, map + Tx 46.4%, shuffled 47.6%, no-person 46.4%; shuffled Tx 64.2%; **planted-H 97.9%** | **promising: +18 points over the strongest control.** Formal pass PENDING Holm across B, C and G (not finished; B full 43.6% was the only one recorded) |
| Region ranking, descriptor (`rank.json`) | T4 three regions: Wi-Fi + map 20.7% vs map order 19.6% (+1.1; −6.6, +10.0); candidate coverage only 38.6%; 10 peaks: +4.5 (−2.4, +11.7) | no ranking gain |
| Region ranking, raw CNN (`rawloc.json`) | T4 three regions: 15.9% vs map-only 19.5%; 10 peaks 18.4% vs 14.0% | no ranking gain |
| Auxiliary Tx-distance supervision, partial (`htx_aux.json`, 5 of 20 runs) | T4 three regions: none 15.3%, near 16.0%, bins 19.5%, regression 17.2%, shuffled 18.9% (map-only 19.5%) | so far no improvement; INCOMPLETE |

## Current interpretation
1. **Walking cue:** a walking hidden person produces a genuine, learnable single-position Wi-Fi cue. The best representation is a raw-amplitude CNN on a 4 s window.
2. **What the cue is:** it is not left/right, ahead/behind, angle or region information.
3. **The one absolute quantity it may carry:** whether the person is near the transmitter (+18 points, independent of the Tx geometry input). This awaits formal multiple-comparison confirmation.
4. **Localization:** none of this has yet improved the actual first search region. The T4 regions cover the person only 39% of the time, which caps any gain.

## How to resume
Run from the project root. Both commands write new files; existing results are kept.
1. **Finish the H verification** (recomputes all 4 targets, about 35 min on CPU). Output: `htx_verify.json` (H, B, C, G and Holm).

   ```powershell
   python -B simulation/v6next/t8p3_htx.py verify
   ```

2. **Finish the auxiliary study** (all 20 runs, about 15 min on GPU, within the P3-A4 cap of 4,500 s). Output: `htx_aux.json` with the primary rule and aux-helps flags. It overwrites the partial run list in that file; the partial numbers are recorded above.

   ```powershell
   python -B simulation/v6next/t8p3_htx.py aux --gpu
   ```

3. **Then:** write the final phase-3 decision report and create the remaining figures. Do not open fresh buildings without approval.

**Figures so far:** `fig1_direction.png`, `fig2_lags.png`, `fig3_representation.png`, `fig5_ranking.png`.
