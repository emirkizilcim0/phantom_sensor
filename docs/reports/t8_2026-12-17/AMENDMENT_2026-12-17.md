# Amendment to Transfer 08 phase 1 (17 Dec 2026, after independent review)
The historical files (`README.md`, `slam_out/v6_next/transfer_08/*`) are unchanged. These corrections supersede the affected statements.

1. **Wrong summary.** The phase-1 summary said "both branches stopped before any fresh test … no branch passed". That was wrong for the radio branch.
   - The OLD Pygame worker MET all five frozen "present" criteria in `spatial.json` (`present=True`): natural 61.4% (CI 54.2–68.4), no-person 48.7%, geometry-only 49.6%, planted 86.6%.
   - I stopped that branch on judgement (nothing to promote; T6 had already failed ranking). This deviated from PLAN.md, which reserved fresh buildings for a passing branch. Only T7 failed (planted 76.4%) and only the funnel failed its rule.
2. **Planted control applied after noise.** `t8_spatial.plant()` multiplied the RECORDED, already noisy amplitude. PLAN.md required injection before receiver noise and normalisation. The OLD recordings hold no clean signal, so the 86.6% / 76.4% figures are post-noise controls. A pre-noise control needs clean renders (Transfer 08 phase 2).
3. **Noise realizations.**
   - The OLD worker seeds `default_rng(0)` once per call. T6 rendered every building in a fresh call, so the same standard-normal sequence is reused across buildings, scaled by each building's noise level and consumed in seeded Feed order.
   - T7 synthesis used `default_rng(808000 + seed)`.
   - So the two backends share the noise DISTRIBUTION (Gaussian, 2% of mean amplitude), not the realization. The phase-1 wording "identical noise convention" meant the distribution only.
   - The descriptors do not encode Feed order (cross-validated R² −0.27).
4. **Reproduction and shortcut audit** (`slam_out/v6_next/transfer_08_phase2/audit_phase1.json`):
   - The 61.4% reproduces bit-identically.
   - **A matcher with NO Wi-Fi input, using only trajectory properties of the walk window, reaches 59.0% (CI 52.5–65.1).** Those properties are mean and spread of speed, net displacement, heading, motion spread and Feed order.
   - Wi-Fi added to those properties gives 59.6%. Paired gain over properties alone: CI −6.1 to +7.8 points. Wi-Fi alone vs properties alone: CI −7.0 to +11.2 points.
   - Removing the candidate–Tx geometry lowers the result to 53.8%.
   - Subsets: speed-matched pairs 59.3%; heading within 45° 62.3%; equidistant (|Δrange| < 0.5 m) 64.6%; adjacent Feed order 62.6%. All intervals are wide.
   - Descriptors do not linearly encode speed, heading or displacement (R² ≈ 0).
   - **Conclusion:** the pair statistic is reproducible but NOT specific to propagation. Trajectory properties that correlate with position in these layouts explain a comparable accuracy, and the 32-building test cannot separate Wi-Fi from them. Any future spatial test must beat a trajectory-nuisance-only matcher.
