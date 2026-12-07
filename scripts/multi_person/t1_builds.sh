#!/bin/bash
# 6 Dec evening: a second training build per training mission, always harsh (smoke / fog / glass / sun ...),
# CPU-only. PROCS = workers. Writes T1_BUILDS_DONE only when every t1 build exists.
cd "/c/Users/Emir/Desktop/Capstone Project/project/kiroshi_optics"
export KIROSHI_BUILD_GPU=0 CUDA_VISIBLE_DEVICES=""
python -u -m models.multi_frames build --set train --train-tag t1 --procs ${PROCS:-2} >> slam_out/build_mp_t1.log 2>&1 \
  || { echo "t1 builder stopped $(date +%H:%M)" >> slam_out/build_mp_t1.log; exit 1; }
python - <<'PY' && echo T1_BUILDS_DONE >> slam_out/build_mp_t1.log
import sys
from pathlib import Path
from models.multi_frames import names_of
miss = [n for n in names_of("train") if Path(f"datasets/robot_rx/{n}.npz").is_file()
        and not Path(f"D:/kiroshi_cache/mp/lidar_{n}_t1.npz").is_file()]
print("t1 builds missing:", len(miss))
sys.exit(1 if miss else 0)
PY
