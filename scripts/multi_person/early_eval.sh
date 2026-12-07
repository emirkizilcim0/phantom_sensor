#!/bin/bash
# 6 Dec 16:30: score the already-built test missions while the rest build. Stopped as soon as the builds finish,
# so the day chain's own `eval_mp run` (which skips everything already scored) never runs at the same time.
cd "/c/Users/Emir/Desktop/Capstone Project/project/kiroshi_optics"
python -u -m models.eval_mp run >> slam_out/eval_mp_early.log 2>&1 &
PID=$!
until grep -q TEST_BUILDS_DONE slam_out/build_mp_test.log 2>/dev/null || ! kill -0 $PID 2>/dev/null; do sleep 10; done
kill $PID 2>/dev/null && echo "early eval stopped $(date +%H:%M)" >> slam_out/eval_mp_early.log
echo EARLY_EVAL_END
