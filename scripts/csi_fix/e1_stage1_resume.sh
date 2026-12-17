#!/bin/bash
# E1 Stage 1 resume chain (14 Dec 2026, 16:3x). The first render attempt died with a Dr.Jit
# CUDA_ERROR_LAUNCH_FAILED after 416/684 missions (3.54 h GPU). The renderer skips missions
# whose file already exists, so this renders only the missing 268 at the same locked settings.
# Budget: render cap 5.9 h total, render + training 7.7 h total (unchanged).
# Up to 3 render attempts in case the CUDA fault recurs; each attempt's wall time is counted.
cd "/c/Users/Emir/Desktop/Capstone Project/project/kiroshi_optics"
L=slam_out/v6/e1/stage1_chain.log
R=slam_out/v6/e1/stage1_render_resume.log
USED=3.54
echo "$(date '+%F %T') RESUME: first attempt crashed (CUDA launch failure) after 416/684 missions, ${USED} h used" >> $L
for attempt in 1 2 3; do
  LEFT=$(python -c "print(round(5.9-$USED,3))")
  if python -c "import sys;sys.exit(0 if $LEFT>0.05 else 1)"; then :; else echo "$(date '+%F %T') render budget exhausted" >> $L; break; fi
  echo "$(date '+%F %T') render attempt $attempt, budget ${LEFT} h" >> $L
  echo "STAGE1_RENDER_RESUME_START attempt $attempt $(date '+%F %T')" >> $R
  t0=$(date +%s)
  python simulation/robot_testing/e1_render.py --budget-h $LEFT >> $R 2>&1
  rc=$?
  t1=$(date +%s)
  USED=$(python -c "print(round($USED+($t1-$t0)/3600,3))")
  echo "STAGE1_RENDER_RESUME_EXIT $rc attempt $attempt $(date '+%F %T') total_render_h $USED" >> $R
  echo "$(date '+%F %T') render attempt $attempt exit $rc, total render ${USED} h" >> $L
  if [ $rc -eq 0 ]; then break; fi
  sleep 20
done
python simulation/robot_testing/e1_render.py --verify > slam_out/v6/e1/stage1_verify.log 2>&1
if [ $? -ne 0 ]; then echo "$(date '+%F %T') VERIFY FAILED after resume - stopping before training" >> $L; exit 1; fi
echo "$(date '+%F %T') verify OK; features" >> $L
python simulation/robot_testing/e1_data.py 8 >> $L 2>&1 || { echo "FEATURES FAILED" >> $L; exit 1; }
H=$(python -c "print(round(min(1.8,7.7-$USED),2))")
echo "$(date '+%F %T') training budget ${H} h (render ${USED} h)" >> $L
python simulation/robot_testing/e1_train.py --variants all --seeds 0 1 --budget-h $H >> $L 2>&1
echo "$(date '+%F %T') training done" >> $L
python simulation/robot_testing/e1_eval.py >> $L 2>&1
echo "$(date '+%F %T') STAGE1_CHAIN_DONE" >> $L
