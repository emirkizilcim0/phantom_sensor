#!/bin/bash
# D3 synthetic physical-cue control queue (CPU, at most 3 concurrent torch processes; memory limit).
cd "$(dirname "$0")/../.."
L=slam_out/v6_next/05_localization/d3_synth/logs; mkdir -p $L
run() { OMP_NUM_THREADS=5 python simulation/v6next/train_v6.py synth --threads 5 "$@" > $L/${@: -1}.log 2>&1; }
run --model e2 --P 5  --tag e2_P5 &
run --model v6 --P 5  --tag v6_P5 &
run --model v6 --P 32 --tag v6_P32 &
wait
run --model e2 --P 32 --tag e2_P32 &
run --model v6 --P 32 --use-csi 0 --tag v6_P32_maponly &
run --model v6 --P 32 --level 0 --tag v6_P32_noise &
wait
echo D3 done
