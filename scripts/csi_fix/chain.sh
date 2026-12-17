#!/bin/bash
# 13 Dec: CSI parsing fix -> caches -> Wi-Fi v5e (v5 recipe) -> comparison. Progress: slam_out/csi_fix/progress
cd "/c/Users/Emir/Desktop/Capstone Project/project/kiroshi_optics"
P=slam_out/csi_fix/progress; log() { echo "$(date +%H:%M) $1" >> $P; }
export KIROSHI_CSI_LAYOUT=espressif
log "caches start"
python -u scripts/csi_fix/prebuild_caches.py > slam_out/csi_fix/caches.log 2>&1 || { log "caches FAILED"; exit 1; }
log "caches done ($(grep -c . slam_out/csi_fix/caches.log) lines)"
KIROSHI_CSI_MULTI=1 KIROSHI_CSI_HALOC=1 KIROSHI_BAD_WIFI=0.3 KIROSHI_CSI_STEP2=1 \
    python -u -m models.csi_presence_free train --checkpoint slam_out/csi_fix/csi_presence_free_v5e.pt \
    > slam_out/csi_fix/wifi_train.log 2>&1 || { log "Wi-Fi training FAILED"; exit 1; }
log "wifi v5e: $(tail -1 slam_out/csi_fix/wifi_train.log | cut -c1-200)"
unset KIROSHI_CSI_LAYOUT
python -u -m models.eval_wifi --old slam_out/step2/csi_presence_free_v5.pt --new slam_out/csi_fix/csi_presence_free_v5e.pt \
    --out slam_out/csi_fix/eval_v5_vs_v5e.json > slam_out/csi_fix/eval.log 2>&1 || { log "eval FAILED"; exit 1; }
python -u -m models.eval_wifi --old slam_out/csi_presence_free_v4.pt --new slam_out/csi_fix/csi_presence_free_v5e.pt \
    --out slam_out/csi_fix/eval_v4_vs_v5e.json > slam_out/csi_fix/eval_v4.log 2>&1 || { log "eval v4 FAILED"; exit 1; }
log "CSI_FIX_DONE"
