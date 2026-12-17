#!/bin/bash
# E1 Stage 1 chain (14 Dec 2026). Do not edit while running. Total GPU budget 7.7 h (render + training).
cd "/c/Users/Emir/Desktop/Capstone Project/project/kiroshi_optics"
L=slam_out/v6/e1/stage1_chain.log
R=slam_out/v6/e1/stage1_render.log
until grep -q STAGE1_RENDER_EXIT $R; do sleep 30; done
echo "$(date '+%F %T') render finished: $(grep RENDER_END $R)" >> $L
python simulation/robot_testing/e1_render.py --verify > slam_out/v6/e1/stage1_verify.log 2>&1
if [ $? -ne 0 ]; then echo "$(date '+%F %T') VERIFY FAILED (incomplete or inconsistent render) - stopping before training" >> $L; exit 1; fi
echo "$(date '+%F %T') verify OK; features" >> $L
python simulation/robot_testing/e1_data.py 8 >> $L 2>&1 || { echo "FEATURES FAILED" >> $L; exit 1; }
H=$(python -c "import re;t=open('$R').read();m=re.findall(r'RENDER_END elapsed ([0-9.]+) h',t);print(round(min(1.8,7.7-float(m[-1])),2))")
echo "$(date '+%F %T') training budget ${H} h" >> $L
python simulation/robot_testing/e1_train.py --variants all --seeds 0 1 --budget-h $H >> $L 2>&1   # one call, one budget
echo "$(date '+%F %T') training done" >> $L
python simulation/robot_testing/e1_eval.py >> $L 2>&1
echo "$(date '+%F %T') STAGE1_CHAIN_DONE" >> $L
