# transfer_02: body model, non-collinear routes and multi-hypothesis localization (16 Dec 2026)

**No reliable Wi-Fi contribution in 14 new buildings.**
- DIV5 MH-CSI 4.149 m vs matched no-CSI 4.060 m; swaps 51% toward the donor.
- Correct side 71.8% vs 63.6% (CI −9 to +29 points).
- The fused model did not learn the strong planted positive control from scratch; **CSI-first pretraining passes it (0.158 m)**, but CSI-first on natural data is worse (5.23 m vs 4.06 m no-CSI); see CSI_FIRST_CONTROL.md.
- B2 body failed the frozen G2 rule, so H4-PO stayed primary.
- 52 of 65 GPU min used.

| record | |
|---|---|
| [Final decision](../../../slam_out/v6_next/transfer_02/FINAL_DECISION.md) | answers and comparison with transfer_01 |
| [Protocol](../../../slam_out/v6_next/transfer_02/TRANSFER_02_PROTOCOL.md) | frozen design, deviation D1 |
| [Body improvements](../../../slam_out/v6_next/transfer_02/BODY_MODEL_IMPROVEMENTS.md) · [validation](../../../slam_out/v6_next/transfer_02/BODY_VALIDATION_RESULTS.md) | B2 vs H4-PO |
| [Trajectory design](../../../slam_out/v6_next/transfer_02/TRAJECTORY_DESIGN.md) · [observability](../../../slam_out/v6_next/transfer_02/TRAJECTORY_OBSERVABILITY.md) | routes and frame |
| [Architecture](../../../slam_out/v6_next/transfer_02/MULTI_HYPOTHESIS_ARCHITECTURE.md) · [training](../../../slam_out/v6_next/transfer_02/TRAINING_RESULTS.md) | MH model |
| [Unseen-room evaluation](../../../slam_out/v6_next/transfer_02/UNSEEN_ROOM_EVALUATION.md) · [ablations](../../../slam_out/v6_next/transfer_02/ABLATION_RESULTS.md) · [limitations](../../../slam_out/v6_next/transfer_02/LIMITATIONS.md) | results |
| [Reproduction](../../../slam_out/v6_next/transfer_02/REPRODUCTION.md) · [Replay (DIV5)](replay_DIV5.html) | |
