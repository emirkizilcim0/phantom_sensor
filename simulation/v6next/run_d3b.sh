#!/bin/bash
# D3b: same control with the planted person response +20 dB (level 10): separates "cue too weak at the physical
# level" from "architecture / recipe cannot learn it". CPU, 3 concurrent processes.
cd "$(dirname "$0")/../.."
L=slam_out/v6_next/05_localization/d3_synth/logs; mkdir -p $L
run() { OMP_NUM_THREADS=5 python simulation/v6next/train_v6.py synth --threads 5 "$@" > $L/${@: -1}.log 2>&1; }
run --model e2 --P 32 --level 10 --tag e2_P32_L10 &
run --model v6 --P 32 --level 10 --tag v6_P32_L10 &
run --model v6 --P 5  --level 10 --tag v6_P5_L10 &
wait
echo D3b done
