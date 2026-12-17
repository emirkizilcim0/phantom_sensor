# Pilot v2: reproduction

**Environment.** Python 3.11.9, NumPy 2.4.6, torch 2.13.0 (CPU is enough), SciPy (convex-hull diagnostic), pyserial and rplidar (hardware only). Windows 11 / PowerShell.

**Code state.** git `39ff83f` plus uncommitted study files (nothing committed): `scripts/real_esp32_v2/*`, `scripts/real_esp32/*` (v1, fail-closed QC).

**Entry point.** Always `python scripts\real_esp32_v2\pilot.py <command>`. A site-packages module named `scripts` shadows `python -m scripts...`.

## CPU tests
**Unit tests** (6 tests, < 1 s):
```powershell
python scripts\real_esp32_v2\test_v2.py
```

**v1 QC regression tests** (11 cases):
```powershell
python scripts\real_esp32\test_qc_session.py
```

**Decision-rule power simulation:**
```powershell
python scripts\real_esp32_v2\pilot.py power --sims 300
```

**Hardware-free end-to-end rehearsal** (about 1–1.5 h CPU; output root must be new):
```powershell
python scripts\real_esp32_v2\pilot.py rehearsal --root D:\kiroshi_study_v2_rehearsal_<date> --epochs 60
```

## Real study
Commands are in `OPERATOR_PROCEDURE.md` §3–§8. Seeds: plans R01 = 2101, R02 = 2102; models seed 0; bootstrap seed 1.

**Study folder layout (`$STUDY`)**

| folder | contents |
|---|---|
| `rooms/<R>/room.json` | surveyed geometry (route frame) |
| `rooms/<R>/plan.json`, `plan.csv` | frozen plan with seeds and hashes |
| `raw/<R>/<trial>__aNN__<time>/` | `session.json`, `csi_raw.txt.gz`, `lidar_scans.npz`, `lidar_log.json`, `odom.npz`, `events.json`, `RAW_SHA256.json` |
| `qc/<R>/<attempt>.json`, `qc/<R>/ledger.jsonl` | QC results and the append-only ledger |
| `processed/<R>/<attempt>.npz` | PASS only: windows, packet counts, measured stop poses, causal maps, raw hashes |
| `dataset/<name>/{index.json, labels.json, inputs.npz}` | selection ledger, labels (audit only), model inputs (whitelist) |
| `results_<name>/{results.json, REPORT.md}` | evaluation output |
