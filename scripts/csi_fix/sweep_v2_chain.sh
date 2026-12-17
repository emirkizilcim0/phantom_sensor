#!/bin/bash
# 13 Dec: observability sweep v2 - starts only after the multi-frequency renders finished (GPU free). Budget-guarded.
cd "/c/Users/Emir/Desktop/Capstone Project/project/kiroshi_optics"
P=slam_out/observability_sweep/v2.progress; log() { echo "$(date +%H:%M) $1" >> $P; }
until grep -q "multi-frequency renders:" slam_out/complex_csi/render.progress 2>/dev/null; do sleep 60; done
log "GPU free (multi-frequency renders done); smoke test"
SV=simulation/robot_testing/observability_sweep_v2.py
mv slam_out/observability_sweep/results_v2.jsonl slam_out/observability_sweep/results_v2_smoke_prev.jsonl 2>/dev/null
SWEEP_BUDGET_MIN=5 python -u $SV run --links 1 --only material > slam_out/observability_sweep/v2_smoke.log 2>&1 || { log "FAILED smoke (v2_smoke.log)"; exit 1; }
grep -q "touch" slam_out/observability_sweep/v2_smoke.log || { log "FAILED smoke: no result lines"; exit 1; }
mv slam_out/observability_sweep/results_v2.jsonl slam_out/observability_sweep/results_v2_smoke.jsonl
log "smoke ok; full sweep (budget 95 min)"
SWEEP_BUDGET_MIN=95 python -u $SV run > slam_out/observability_sweep/v2_run.log 2>&1 || { log "FAILED run (v2_run.log)"; exit 1; }
log "SWEEP_V2_DONE $(grep -c . slam_out/observability_sweep/results_v2.jsonl) renders"
