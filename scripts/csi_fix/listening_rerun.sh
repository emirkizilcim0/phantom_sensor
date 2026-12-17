#!/bin/bash
# 13 Dec: rerun ONLY the listening-policy experiment (same settings as final_chain.sh), with failure checks.
# The three-stop spatial evaluation in final_chain.sh is not touched. Progress: slam_out/listening/rerun.progress
cd "/c/Users/Emir/Desktop/Capstone Project/project/kiroshi_optics"
P=slam_out/listening/rerun.progress; log() { echo "$(date +%H:%M) $1" >> $P; }
fail() { log "FAILED: $1"; exit 1; }
LP=simulation/robot_testing/listening_policy.py; WIFI=slam_out/csi_fix/csi_presence_free_v5e.pt
lines() { [ -f "$1" ] && grep -c . "$1" || echo 0; }
log "rerun start"
python -m py_compile $LP || fail "listening_policy.py does not compile"
# 1. end-to-end check through the real command line (1 room, 1 policy, 10 s budget, few rays; deleted afterwards)
rm -f slam_out/listening/closed_loop_dev_0-0_smoke.jsonl
python -u $LP closed-loop --rooms dev:0-0 --wifi $WIFI --policies stay --budget 10 --rays 20000 --tag _smoke \
    > slam_out/listening/smoke.log 2>&1 || fail "smoke run exit code (slam_out/listening/smoke.log)"
[ "$(lines slam_out/listening/closed_loop_dev_0-0_smoke.jsonl)" -eq 3 ] || fail "smoke run wrote $(lines slam_out/listening/closed_loop_dev_0-0_smoke.jsonl) of 3 missions"
rm -f slam_out/listening/closed_loop_dev_0-0_smoke*.json*
log "smoke ok"
# 2. travel-cost tuning on development rooms 0-3 (measured IG, three costs): 4 rooms x 3 scenarios = 12 missions each
for c in 0.0 0.01 0.03; do
    python -u $LP closed-loop --rooms dev:0-3 --wifi $WIFI --policies "measured IG" --travel-cost $c --tag _cost$c \
        >> slam_out/listening/tuning.log 2>&1 || fail "tuning cost $c exit code"
    n=$(lines slam_out/listening/closed_loop_dev_0-3_cost$c.jsonl)
    [ "$n" -eq 12 ] || fail "tuning cost $c wrote $n of 12 missions"
done
COST=$(python -c "
import json
best=None
for c in ('0.0','0.01','0.03'):
    rows=[json.loads(x) for x in open(f'slam_out/listening/closed_loop_dev_0-3_cost{c}.jsonl')]
    det=sum(r['final_p']>=0.8 for r in rows if r['person'])/max(1,sum(r['person'] for r in rows))
    fa=sum(r['final_p']>=0.8 for r in rows if not r['person'])/max(1,sum(not r['person'] for r in rows))
    k=(det-fa,-float(c))
    if best is None or k>best[0]: best=(k,c)
print(best[1])") || fail "travel-cost selection"
[ -n "$COST" ] || fail "no travel cost chosen"
log "travel cost chosen on dev: $COST"
# 3. test rooms, all five policies: 6 rooms x 3 scenarios x 5 policies = 90 missions per half
python -u $LP closed-loop --rooms test:0-5 --wifi $WIFI --travel-cost $COST > slam_out/listening/test_a.log 2>&1 &
PA=$!
python -u $LP closed-loop --rooms test:6-11 --wifi $WIFI --travel-cost $COST > slam_out/listening/test_b.log 2>&1
RB=$?
wait $PA; RA=$?
[ $RA -eq 0 ] || fail "test rooms 0-5 exit code $RA"
[ $RB -eq 0 ] || fail "test rooms 6-11 exit code $RB"
na=$(lines slam_out/listening/closed_loop_test_0-5.jsonl); nb=$(lines slam_out/listening/closed_loop_test_6-11.jsonl)
[ "$na" -eq 90 ] || fail "test rooms 0-5 wrote $na of 90 missions"
[ "$nb" -eq 90 ] || fail "test rooms 6-11 wrote $nb of 90 missions"
cat slam_out/listening/closed_loop_test_0-5.jsonl slam_out/listening/closed_loop_test_6-11.jsonl > slam_out/listening/closed_loop_test_all.jsonl
python $LP summarise --file slam_out/listening/closed_loop_test_all.jsonl > slam_out/listening/test_summary.log 2>&1 || fail "summary"
[ -s slam_out/listening/closed_loop_test_all_summary.json ] || fail "summary file missing or empty"
log "LISTENING_DONE (180 test missions)"
