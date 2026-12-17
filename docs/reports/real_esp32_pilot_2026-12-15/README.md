# Real ESP32 localization pilot v2: index (15 Dec 2026)

**Brief:** `CLAUDE_PROMPT.md` (Codex, approved by Emir). **Status:** prepared and CPU-tested. **No real recording yet.**

| file | content |
|---|---|
| `PROTOCOL_v2.md` | frozen design: question, per-room design, allowed and forbidden inputs, QC, analyses |
| `DECISION_RULES.md` | frozen verdict rules, missing-data handling, what follows each outcome |
| `OPERATOR_PROCEDURE.md` | **printable** hardware list, floor diagram, checklists, per-trial keys, all PowerShell commands, on-site rehearsal |
| `ROOM_TEMPLATE_R01.json`, `ROOM_TEMPLATE_R02.json` | blank surveyed-geometry templates (route frame) |
| `power_simulation.json` | Monte-Carlo behaviour of the decision rule under the planned design |
| `SYNTHETIC_REHEARSAL_RESULTS.md` | hardware-free end-to-end rehearsal: commands, outputs, checks |
| `REPRODUCTION.md` | code, versions, commands |
| `rehearsal_run.log` | raw console output of the rehearsal |

**Code:** `scripts/real_esp32_v2/`

| file | role |
|---|---|
| `pilot.py` | entry point for every command |
| `common.py` | ESP-CSI parsing, I/Q layout fixture, frames, room schema |
| `plan.py` | frozen seeded plans, swap pairs |
| `record.py` | study recorder: raw CSI lines, every LiDAR scan with sequence numbers and error logging, attempts |
| `qc.py` | fail-closed QC, processed windows on PASS only |
| `dataset.py` | retry grouping, frozen selection rule, separate inputs and labels, input whitelist |
| `evaluate.py` | learned model, the 4 analyses, controls, decision |
| `power.py` | decision-rule simulation |
| `synth.py`, `rehearsal.py` | hardware-free rehearsal |
| `tools.py` | `qc-all`, `status` |

**Related errata and earlier reports**
- `../../../slam_out/v6/e2_pilots/ERRATUM_2026-12-15.md`
- The E2 final decision, position report and RF report are unchanged (pointers appended).
- The older protocols remain in `slam_out/v6/e2_0/REAL_ESP32_*.md`.
