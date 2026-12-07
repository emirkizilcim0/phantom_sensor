#!/bin/bash
# 6 Dec: everything after the renders, resumable (each step skips what is done). Progress: slam_out/day.progress
cd "/c/Users/Emir/Desktop/Capstone Project/project/kiroshi_optics"
P=slam_out/day.progress
log() { echo "$1 $(date +%H:%M)" >> $P; }
export KIROSHI_BUILD_GPU=1
log "day chain start"

# 1. renders: both workers finished, then retry anything missing
until grep -q RENDER_MULTI_DONE slam_out/render_multi_gpu.log && grep -q RENDER_MULTI_DONE slam_out/render_multi_cpu1.log; do sleep 60; done
python - <<'EOF'
import json, pathlib
for j in json.load(open("slam_out/multi_missions.json")):
    if not pathlib.Path(f"datasets/robot_rx/{j['name']}.npz").is_file():
        pathlib.Path(f"slam_out/render_locks/{j['name']}.lock").unlink(missing_ok=True)
EOF
python -u slam_out/chain_scripts/render_multi.py --worker retry >> slam_out/render_multi_gpu.log 2>&1
log "renders: $(ls datasets/robot_rx | grep -cE '^(multi_|up)[^.]*\.npz$') of 44"

# 2. the Wi-Fi network: retrain (multi-person missions, HALOC, bad-Wi-Fi days) in the background, choose on validation
(
  [ -f slam_out/csi_v4.done ] || { KIROSHI_CSI_MULTI=1 KIROSHI_CSI_HALOC=1 KIROSHI_BAD_WIFI=0.3 python -u -m models.csi_presence_free train \
      --checkpoint slam_out/csi_presence_free_v4.pt > slam_out/csi_v4_train.log 2>&1 && touch slam_out/csi_v4.done; }
  [ -f slam_out/mp_wifi_choice.txt ] || python -u -m models.eval_wifi --choose > slam_out/csi_v4_choose.log 2>&1
  echo "wifi choice: $(cat slam_out/mp_wifi_choice.txt) $(date +%H:%M)" >> $P
) &
WIFI=$!

# 3. the remaining training / validation builds (multi-person missions rendered after the first build run started)
until grep -q BUILD_TRAIN_DONE slam_out/build_mp_train.log; do sleep 60; done
python -u -m models.multi_frames build --set validation --procs 2 >> slam_out/build_mp_val.log 2>&1
python -u -m models.multi_frames build --set train --procs 2 >> slam_out/build_mp_train.log 2>&1
log "train / validation builds: $(ls /d/kiroshi_cache/mp/lidar_*.npz | wc -l) files"

# 4. test builds in the background (unseen rooms, Area_6, new buildings; 5 conditions + smoke without the cleaner)
(
  for s in test_area6 test_procedural test_rooms; do
    python -u -m models.multi_frames build --set $s --procs 2 --raw >> slam_out/build_mp_test.log 2>&1
  done
  echo TEST_BUILDS_DONE >> slam_out/build_mp_test.log
) &

# 5. the networks (after the Wi-Fi choice: their inputs depend on it)
wait $WIFI
[ -f slam_out/presence_mp.done ] || { python -u -m models.multi_person_nets train-presence --steps 3000 --lr 5e-4 \
    > slam_out/presence_mp_train.log 2>&1 && touch slam_out/presence_mp.done; }
log "presence network: $(tail -1 slam_out/presence_mp_train.log | cut -c1-120)"
[ -f slam_out/localization_mp.done ] || { python -u -m models.multi_person_nets train-localization --steps 4000 --lr 6e-4 \
    > slam_out/localization_mp_train.log 2>&1 && touch slam_out/localization_mp.done; }
log "localization network: $(tail -1 slam_out/localization_mp_train.log | cut -c1-120)"
[ -f slam_out/fusion_mp.done ] || { python -u -m models.multi_person_nets train-fusion --steps 2000 \
    > slam_out/fusion_mp_train.log 2>&1 && touch slam_out/fusion_mp.done; }
log "fusion network: $(tail -1 slam_out/fusion_mp_train.log | cut -c1-120)"

# 6. final tests on unseen rooms
until grep -q TEST_BUILDS_DONE slam_out/build_mp_test.log 2>/dev/null; do sleep 60; done
log "test builds: $(ls /d/kiroshi_cache/mp/lidar_*.npz | wc -l) files"
python -u -m models.eval_mp run > slam_out/eval_mp.log 2>&1
python -u -m models.eval_mp report >> slam_out/eval_mp.log 2>&1
python -u -m models.eval_wifi > slam_out/eval_wifi.log 2>&1
log "DAY CHAIN DONE"
echo DAY_CHAIN_DONE
