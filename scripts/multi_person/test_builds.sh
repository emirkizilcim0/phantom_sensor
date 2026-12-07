#!/bin/bash
# 6 Dec: test builds CPU-only (GPU build workers reserved ~4.3 GB of commit each). PROCS = workers (default 2).
# Stops if a builder is stopped (memory watchdog) and writes TEST_BUILDS_DONE only when every test build exists.
cd "/c/Users/Emir/Desktop/Capstone Project/project/kiroshi_optics"
export KIROSHI_BUILD_GPU=0 CUDA_VISIBLE_DEVICES=""
SETS=${SETS:-"test_area6 test_procedural test_rooms"}
for s in $SETS; do
  python -u -m models.multi_frames build --set $s --procs ${PROCS:-2} --raw >> slam_out/build_mp_test.log 2>&1 \
    || { echo "builder for $s stopped $(date +%H:%M)" >> slam_out/build_mp_test.log; exit 1; }
done
python - <<'EOF' && echo TEST_BUILDS_DONE >> slam_out/build_mp_test.log
import sys
from pathlib import Path
from models.multi_frames import names_of
import simulation.lidar_conditions as lc
C = Path("D:/kiroshi_cache/mp")
tags = list(lc.TEST_CONDITIONS) + ["smoke_medium_raw", "smoke_dense_raw"]
miss = [f"{n}_{t}" for s in ("test_area6", "test_procedural", "test_rooms") for n in names_of(s)
        if Path(f"datasets/robot_rx/{n}.npz").is_file() for t in tags if not (C / f"lidar_{n}_{t}.npz").is_file()]
print("test builds missing:", len(miss), miss[:10])
sys.exit(1 if miss else 0)
EOF
