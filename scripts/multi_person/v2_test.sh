#!/bin/bash
# 6 Dec evening: after round-2 training, (1) validation gate: the v2 fusion network must beat v1's validation score
# (presence / localization start from v1, so their best checkpoint is never below v1 on validation);
# (2) only then the unseen test, two evaluators in parallel, compared run by run with v1 (models/compare_mp.py).
cd "/c/Users/Emir/Desktop/Capstone Project/project/kiroshi_optics"
P=slam_out/day.progress
log() { echo "$1 $(date +%H:%M)" >> $P; }
until grep -q "v2 fusion:" $P || grep -q "v2 .*FAILED" $P; do sleep 30; done
grep -q "v2 fusion:" $P || { echo V2_TEST_SKIPPED; exit 1; }
python - <<'EOF' > slam_out/mp_v2/validation_gate.txt
import json, re
best = max(json.loads(m.group(1))["score"] for m in re.finditer(r"validation (\{.*\})", open("slam_out/mp_v2/fusion_train.log").read()))
v1 = 1.0142
print(f"fusion validation score v2 {best:.4f} vs v1 {v1:.4f}: {'PASS' if best > v1 else 'FAIL'}")
EOF
log "v2 validation gate: $(cat slam_out/mp_v2/validation_gate.txt)"
grep -q PASS slam_out/mp_v2/validation_gate.txt || { echo V2_NOT_BETTER_ON_VALIDATION; exit 0; }
CK="--presence-ck slam_out/mp_v2/presence_mp.pt --localization-ck slam_out/mp_v2/localization_mp.pt --fusion-ck slam_out/mp_v2/fusion_mp.pt --no-installed"
python -u -m models.eval_mp run --sets test_rooms --out slam_out/eval_mp_v2_a.json $CK > slam_out/mp_v2/eval_a.log 2>&1 &
A=$!
python -u -m models.eval_mp run --sets test_area6,test_procedural --out slam_out/eval_mp_v2_b.json $CK > slam_out/mp_v2/eval_b.log 2>&1
wait $A
python -u -m models.compare_mp slam_out/eval_mp_v2_a.json slam_out/eval_mp_v2_b.json > slam_out/mp_v2/compare.log 2>&1
log "v2 unseen test done ($(head -1 slam_out/mp_v2/compare.log))"
echo V2_TEST_DONE
