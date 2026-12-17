#!/bin/bash
# v6 Phase 3 GPU chain (13 Dec 2026). Do not edit while running. Each step has its own budget (minutes).
cd "/c/Users/Emir/Desktop/Capstone Project/project/kiroshi_optics"
L=slam_out/v6/phase3_observability/chain.log
S=simulation/robot_testing/v6_geometry_audit.py
echo "$(date +%T) START candidates" >> $L
V6_CANDIDATES=1 V6_ONLY="centreline d10 " V6_BUDGET_MIN=15 V6_OUT=../phase3_observability/candidates.jsonl python $S room >> $L 2>&1 || echo "$(date +%T) FAILED candidates" >> $L
echo "$(date +%T) START convergence E" >> $L
V6_CONFIG="E centreline d10" V6_BUDGET_MIN=14 python $S convergence >> $L 2>&1 || echo "$(date +%T) FAILED convergence E" >> $L
echo "$(date +%T) START motion E" >> $L
V6_CONFIG="E centreline d10" python $S motion >> $L 2>&1 || echo "$(date +%T) FAILED motion E" >> $L
echo "$(date +%T) START convergence G" >> $L
V6_CONFIG="G centreline d10 muscle cross-plates + edge diffraction" V6_BUDGET_MIN=20 python $S convergence >> $L 2>&1 || echo "$(date +%T) FAILED convergence G" >> $L
echo "$(date +%T) CHAIN_DONE" >> $L
