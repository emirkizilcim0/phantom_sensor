#!/bin/bash
# 13 Dec: complex-CSI and multi-frequency simulator renders (DEVELOPMENT rooms only) - start only after the
# protected pipeline (final_chain + two-window/three-state) has finished. Progress: slam_out/complex_csi/render.progress
cd "/c/Users/Emir/Desktop/Capstone Project/project/kiroshi_optics"
P=slam_out/complex_csi/render.progress; log() { echo "$(date +%H:%M) $1" >> $P; }
until grep -q "FINAL_CHAIN_DONE\|FAILED" slam_out/final_chain.progress 2>/dev/null && grep -q "^saved" slam_out/three_state/run.log 2>/dev/null; do sleep 120; done
log "protected pipeline finished; complex renders start"
python -u simulation/robot_testing/complex_csi_study.py render --rooms 0-11 --carriers 2.462e9 --matched-only > slam_out/complex_csi/render_sim.log 2>&1
log "complex single-channel renders: $(grep -c ' ok' slam_out/complex_csi/render_sim.log) rooms"
python -u simulation/robot_testing/multifrequency_study.py render --rooms 0-11 > slam_out/multifrequency/render.log 2>&1
log "multi-frequency renders: $(grep -c ' ok' slam_out/multifrequency/render.log) rooms"
OMP_NUM_THREADS=2 python -u simulation/robot_testing/complex_csi_study.py evaluate > slam_out/complex_csi/sim_eval.log 2>&1
log "complex controlled (dev) evaluated"
OMP_NUM_THREADS=2 python -u simulation/robot_testing/multifrequency_study.py evaluate > slam_out/multifrequency/eval.log 2>&1
log "COMPLEX_CHAIN_DONE"
