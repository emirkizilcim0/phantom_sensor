#!/bin/bash
# 7 Dec: the system with the smoke-trained person detector ("v3"), end to end, with two gates.
#   gate 1: the smoke-trained detector must beat the installed one in medium smoke and not lose in clear air
#   builds: train / validation / test missions rebuilt with the new detector into D:/kiroshi_cache/mp_det2
#           (same scans as before: same seeds; only the detector differs), CPU-only, 3 workers
#   networks: presence / localization fine-tuned from the installed ones, fusion retrained -> slam_out/mp_v3/
#   gate 2: v3 fusion validation score must beat the installed system's (1.0142)
#   test: the unseen test runs, compared run by run with the installed system (models/compare_mp.py)
# Nothing installed here; the installed system and its builds are never touched. Progress: slam_out/day.progress
cd "/c/Users/Emir/Desktop/Capstone Project/project/kiroshi_optics"
P=slam_out/day.progress
log() { echo "$1 $(date +%H:%M)" >> $P; }
export KIROSHI_MP_CACHE=D:/kiroshi_cache/mp_det2 KIROSHI_DETECTOR=slam_out/det_smoke/lidar_person.pt
mkdir -p slam_out/mp_v3 "$KIROSHI_MP_CACHE"
log "v3 chain start"

# gate 1
python - <<'EOF' > slam_out/mp_v3/gate1.txt
import json
e = json.load(open("slam_out/det_smoke/evaluation.json"))
old, new = e["smoke_medium"]["installed"], e["smoke_medium"]["smoke-trained"]
c_old, c_new = e["clear"]["installed"], e["clear"]["smoke-trained"]
ok = new["ap"] > old["ap"] + 0.02 and c_new["ap"] >= c_old["ap"] - 0.01
print(f"detector AP medium smoke {old['ap']} -> {new['ap']}, clear {c_old['ap']} -> {c_new['ap']}: {'PASS' if ok else 'FAIL'}")
EOF
log "v3 gate 1: $(cat slam_out/mp_v3/gate1.txt)"
grep -q PASS slam_out/mp_v3/gate1.txt || { echo V3_STOPPED_GATE1; exit 0; }

# builds (CPU-only: the GPU stays free; at most ~11 GB of commit with 3 workers)
build() {   # $1 = set, $2.. = extra args; two tries (a second run only does what is missing)
  for try in 1 2; do
    KIROSHI_BUILD_GPU=0 CUDA_VISIBLE_DEVICES="" python -u -m models.multi_frames build --set $1 --procs 3 "${@:2}" \
        >> slam_out/mp_v3/builds.log 2>&1 || { log "v3 builder for $1 stopped (try $try)"; }
  done
}
build validation
build train
for s in test_rooms test_area6 test_procedural; do build $s; done
python - <<'EOF' > slam_out/mp_v3/builds_check.txt
import os
from pathlib import Path
from models.multi_frames import names_of
import simulation.lidar_conditions as lc
C = Path(os.environ["KIROSHI_MP_CACHE"])
need = [f"{n}_t0" for n in names_of("train")] + [f"{n}_{t}" for n in names_of("validation") for t in ("clear", "harsh0")]
need += [f"{n}_{t}" for s in ("test_rooms", "test_area6", "test_procedural") for n in names_of(s) for t in lc.TEST_CONDITIONS]
miss = [x for x in need if not (C / f"lidar_{x}.npz").is_file()]
print(f"builds: {len(need) - len(miss)} of {len(need)}; missing {miss[:8]}")
EOF
log "v3 $(cat slam_out/mp_v3/builds_check.txt)"
grep -q "missing \[\]" slam_out/mp_v3/builds_check.txt || { echo V3_STOPPED_BUILDS; exit 1; }

# networks (GPU), from the installed ones
python -u -m models.multi_person_nets train-presence --resume slam_out/presence_mp.pt --steps 1200 --lr 2e-4 \
    --checkpoint slam_out/mp_v3/presence_mp.pt > slam_out/mp_v3/presence_train.log 2>&1 || { log "v3 presence FAILED"; exit 1; }
log "v3 presence: $(tail -1 slam_out/mp_v3/presence_train.log | cut -c1-110)"
python -u -m models.multi_person_nets train-localization --resume slam_out/localization_mp.pt --steps 1600 --lr 3e-4 \
    --checkpoint slam_out/mp_v3/localization_mp.pt > slam_out/mp_v3/localization_train.log 2>&1 || { log "v3 localization FAILED"; exit 1; }
log "v3 localization: $(tail -1 slam_out/mp_v3/localization_train.log | cut -c1-110)"
python -u -m models.multi_person_nets train-fusion --steps 2000 --fusion-missions 60 \
    --presence-ck slam_out/mp_v3/presence_mp.pt --localization-ck slam_out/mp_v3/localization_mp.pt \
    --fusion-out slam_out/mp_v3/fusion_mp.pt > slam_out/mp_v3/fusion_train.log 2>&1 || { log "v3 fusion FAILED"; exit 1; }
log "v3 fusion: $(tail -1 slam_out/mp_v3/fusion_train.log | cut -c1-110)"

# gate 2
python - <<'EOF' > slam_out/mp_v3/gate2.txt
import json, re
best = max(json.loads(m.group(1))["score"] for m in re.finditer(r"validation (\{.*\})", open("slam_out/mp_v3/fusion_train.log").read()))
print(f"fusion validation score v3 {best:.4f} vs installed 1.0142: {'PASS' if best > 1.0142 else 'FAIL'}")
EOF
log "v3 gate 2: $(cat slam_out/mp_v3/gate2.txt)"

# the unseen test (run also after a gate-2 FAIL, as information; the decision stays with the gates)
CK="--presence-ck slam_out/mp_v3/presence_mp.pt --localization-ck slam_out/mp_v3/localization_mp.pt --fusion-ck slam_out/mp_v3/fusion_mp.pt --no-installed"
python -u -m models.eval_mp run --sets test_rooms --out slam_out/eval_mp_v3_a.json $CK > slam_out/mp_v3/eval_a.log 2>&1 &
A=$!
python -u -m models.eval_mp run --sets test_area6,test_procedural --out slam_out/eval_mp_v3_b.json $CK > slam_out/mp_v3/eval_b.log 2>&1
wait $A
COMPARE_OUT=slam_out/mp_v3/compare_mp.json python -u -m models.compare_mp slam_out/eval_mp_v3_a.json slam_out/eval_mp_v3_b.json > slam_out/mp_v3/compare.log 2>&1
log "v3 unseen test done ($(head -1 slam_out/mp_v3/compare.log))"
echo V3_CHAIN_DONE
