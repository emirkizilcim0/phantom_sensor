#!/bin/bash
# 13 Dec: after the pilot render -> Task 1 dev evaluation, (expand dev if promising), test renders,
# Task 5 travel-cost tuning (dev) and test closed loop, then Task 1 final test (once). Progress: slam_out/final_chain.progress
cd "/c/Users/Emir/Desktop/Capstone Project/project/kiroshi_optics"
P=slam_out/final_chain.progress; log() { echo "$(date +%H:%M) $1" >> $P; }
SF=simulation/robot_testing/spatial_feasibility.py; LP=simulation/robot_testing/listening_policy.py
WIFI=slam_out/csi_fix/csi_presence_free_v5e.pt
until grep -q "RENDER_DONE" slam_out/spatial/render_dev_pilot.log 2>/dev/null; do sleep 60; done
log "pilot render done: $(grep -c ' ok' slam_out/spatial/render_dev_pilot.log) ok"
python -u $SF features > slam_out/spatial/features_pilot.log 2>&1 && python -u $SF evaluate > slam_out/spatial/evaluate_pilot.log 2>&1 || { log "pilot evaluation FAILED"; exit 1; }
cp slam_out/spatial/dev.json slam_out/spatial/dev_pilot.json
PROMISING=$(python -c "
import json; r=json.load(open('slam_out/spatial/dev_pilot.json')); c=r['choice']; d=r['dev']['matched']
e, dd = d[c['E']]['acc'], d[c['D']]['acc']; print(int(e >= 0.65 and e - dd >= 0.03))")
log "pilot: E $(python -c "import json;r=json.load(open('slam_out/spatial/dev_pilot.json'));print({k:r['dev']['matched'][v]['acc'] for k,v in r['choice'].items()})") promising=$PROMISING"
python -u $SF render --rooms test:0-11 --procs 2 > slam_out/spatial/render_test.log 2>&1
log "test render done: $(grep -c ' ok' slam_out/spatial/render_test.log) ok"
if [ "$PROMISING" = "1" ]; then
    python -u $SF render --rooms dev:12-23 --procs 2 > slam_out/spatial/render_dev_more.log 2>&1
    log "extra dev rooms rendered (pilot promising)"
fi
# Task 5 tuning on dev rooms (measured IG, three travel costs), sequential: keeps at most 3 GPU processes
for c in 0.0 0.01 0.03; do python -u $LP closed-loop --rooms dev:0-3 --wifi $WIFI --policies "measured IG" --travel-cost $c --tag _cost$c >> slam_out/listening/tuning.log 2>&1; done
COST=$(python -c "
import json
best=None
for c in ('0.0','0.01','0.03'):
    rows=[json.loads(x) for x in open(f'slam_out/listening/closed_loop_dev_0-3_cost{c}.jsonl')]
    det=sum(r['final_p']>=0.8 for r in rows if r['person'])/max(1,sum(r['person'] for r in rows))
    fa=sum(r['final_p']>=0.8 for r in rows if not r['person'])/max(1,sum(not r['person'] for r in rows))
    k=(det-fa,-float(c))
    if best is None or k>best[0]: best=(k,c)
print(best[1])")
log "travel cost chosen on dev: $COST"
python -u $LP closed-loop --rooms test:0-5 --wifi $WIFI --travel-cost $COST > slam_out/listening/test_a.log 2>&1 &
python -u $LP closed-loop --rooms test:6-11 --wifi $WIFI --travel-cost $COST > slam_out/listening/test_b.log 2>&1
wait
cat slam_out/listening/closed_loop_test_0-5.jsonl slam_out/listening/closed_loop_test_6-11.jsonl > slam_out/listening/closed_loop_test_all.jsonl
python $LP summarise --file slam_out/listening/closed_loop_test_all.jsonl > slam_out/listening/test_summary.log 2>&1
log "closed loop test done"
python -u $SF features > slam_out/spatial/features_final.log 2>&1 && python -u $SF evaluate --final > slam_out/spatial/evaluate_final.log 2>&1 || { log "final evaluation FAILED"; exit 1; }
log "FINAL_CHAIN_DONE $(python -c "import json;print(json.load(open('slam_out/spatial/final.json'))['final']['verdict'])")"
