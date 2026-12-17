# V6-next, phases A–F preparation (15 Dec 2026)

First-semester simulation programme. The physical ESP32 pilot is paused; see [PAUSED](../real_esp32_pilot_2026-12-15/PAUSED_2026-12-15.md).

This phase used **0 GPU seconds**: CPU analysis, CPU controls and code only. Full records are in `slam_out/v6_next/`.

| document | content |
|---|---|
| [Decision point 1](../../../slam_out/v6_next/V6_DECISION_POINT_1.md) | Verified root causes, recommended body and model, smallest decisive GPU experiment, frozen criteria |
| [Root-cause analysis](../../../slam_out/v6_next/01_root_cause/V6_ROOT_CAUSE_ANALYSIS.md) | Hypotheses A–J with evidence, D1/D2/D3 |
| [Body research](../../../slam_out/v6_next/02_body_research/V6_BODY_RESEARCH.md) · [candidates](../../../slam_out/v6_next/02_body_research/V6_BODY_CANDIDATES.md) · [validation rules](../../../slam_out/v6_next/02_body_research/V6_BODY_VALIDATION_RULES.md) · [figure](../../../slam_out/v6_next/02_body_research/fig_body_po_vs_go.png) | Why ray-optical bodies fail; the H4-PO hybrid body |
| [Dataset design](../../../slam_out/v6_next/04_dataset_design/V6_DATASET_DESIGN.md) | Stage F (12 rooms × 32 positions) and stage L; splits, levels 1–4, cost |
| [Synthetic control results](../../../slam_out/v6_next/05_localization/d3_synth/D3_SUMMARY.md) | E2 vs V6 on a physical point-scatterer cue |
| [Inventory](../../../slam_out/v6_next/00_project_audit/RESEARCH_STATE_INVENTORY.md) · [decision log](../../../slam_out/v6_next/DECISION_LOG.md) · [compute ledger](../../../slam_out/v6_next/CPU_LEDGER.md) | State of models, data and defects |

Code: `simulation/v6next/`. It is isolated: no deployed model or historical script was modified. Run `python simulation/v6next/test_v6next.py`; all 10 tests pass.
