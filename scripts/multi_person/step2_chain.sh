#!/bin/bash
# Step 2 (12 Dec 2026), unattended: builds -> Wi-Fi network v5 -> presence / localization / fusion -> tests.
# Rule written before training: slam_out/step2/install_rule.txt. Nothing is installed here.
# Progress: slam_out/step2/chain.progress
cd "/c/Users/Emir/Desktop/Capstone Project/project/kiroshi_optics"
P=slam_out/step2/chain.progress
log() { echo "$(date +%H:%M) $1" >> $P; }
mkdir -p slam_out/step2
until grep -q "STEP2_MISSIONS_DONE" slam_out/step2_gen.log 2>/dev/null; do sleep 60; done
log "missions done: $(grep -c ' ok' slam_out/step2_gen.log) ok, $(grep -c FAILED slam_out/step2_gen.log) failed"

# 1. LiDAR builds of the new missions (networks on the GPU; old builds are reused)
export KIROSHI_STEP2=1 KIROSHI_BUILD_GPU=1
for s in train validation step2_test; do
    python -u -m models.multi_frames build --set $s --procs 3 >> slam_out/step2/builds.log 2>&1
    log "builds $s: $(tail -1 slam_out/step2/builds.log)"
done
unset KIROSHI_BUILD_GPU

# 2. Wi-Fi network v5: old + step-2 simulated missions, 3DO and HALOC real recordings, bad-Wi-Fi days
KIROSHI_CSI_MULTI=1 KIROSHI_CSI_HALOC=1 KIROSHI_BAD_WIFI=0.3 KIROSHI_CSI_STEP2=1 \
    python -u -m models.csi_presence_free train --checkpoint slam_out/step2/csi_presence_free_v5.pt \
    > slam_out/step2/wifi_train.log 2>&1 || { log "Wi-Fi training FAILED"; exit 1; }
log "wifi v5: $(tail -1 slam_out/step2/wifi_train.log | cut -c1-160)"
python -u -m models.eval_wifi --old slam_out/csi_presence_free_v4.pt --new slam_out/step2/csi_presence_free_v5.pt \
    > slam_out/step2/eval_wifi.log 2>&1
log "wifi compare done"

# 3. presence / localization / fusion reading the v5 Wi-Fi network
export KIROSHI_MP_CSI=slam_out/step2/csi_presence_free_v5.pt
python -u -m models.multi_person_nets train-presence --resume slam_out/presence_mp.pt --steps 1500 --lr 2e-4 \
    --checkpoint slam_out/step2/presence_mp.pt > slam_out/step2/presence_train.log 2>&1 || { log "presence FAILED"; exit 1; }
log "presence: $(tail -1 slam_out/step2/presence_train.log | cut -c1-120)"
python -u -m models.multi_person_nets train-localization --resume slam_out/localization_mp.pt --steps 1600 --lr 3e-4 \
    --checkpoint slam_out/step2/localization_mp.pt > slam_out/step2/localization_train.log 2>&1 || { log "localization FAILED"; exit 1; }
log "localization: $(tail -1 slam_out/step2/localization_train.log | cut -c1-120)"
python -u -m models.multi_person_nets train-fusion --steps 3000 --fusion-missions 999 --fusion-length 400 --select deployed \
    --presence-ck slam_out/step2/presence_mp.pt --localization-ck slam_out/step2/localization_mp.pt \
    --fusion-out slam_out/step2/fusion_mp.pt --feature-cache D:/kiroshi_cache/fusion_feats_step2.pkl \
    > slam_out/step2/fusion_train.log 2>&1 || { log "fusion FAILED"; exit 1; }
log "fusion: $(tail -1 slam_out/step2/fusion_train.log | cut -c1-120)"

# 4. tests (rule A: old 162 unseen runs, same validation as v4's earlier test; rule B: the new realistic test)
CK="--presence-ck slam_out/step2/presence_mp.pt --localization-ck slam_out/step2/localization_mp.pt --fusion-ck slam_out/step2/fusion_mp.pt --no-installed"
( unset KIROSHI_STEP2; python -u -m models.eval_mp run --sets test_rooms --out slam_out/step2/eval_v6_a.json $CK > slam_out/step2/eval_v6_a.log 2>&1 ) &
( unset KIROSHI_STEP2; python -u -m models.eval_mp run --sets test_area6,test_procedural --out slam_out/step2/eval_v6_b.json $CK > slam_out/step2/eval_v6_b.log 2>&1 )
wait
COMPARE_BASE=slam_out/eval_mp_v4_a.json,slam_out/eval_mp_v4_b.json COMPARE_OUT=slam_out/step2/compare_old_test.json \
    python -u -m models.compare_mp slam_out/step2/eval_v6_a.json slam_out/step2/eval_v6_b.json > slam_out/step2/compare_old_test.log 2>&1
log "rule A test done"
( unset KIROSHI_MP_CSI; python -u -m models.eval_mp run --sets step2_test --out slam_out/step2/eval_v4_step2test.json --no-installed \
    > slam_out/step2/eval_v4_step2test.log 2>&1 ) &
python -u -m models.eval_mp run --sets step2_test --out slam_out/step2/eval_v6_step2test.json $CK > slam_out/step2/eval_v6_step2test.log 2>&1
wait
COMPARE_BASE=slam_out/step2/eval_v4_step2test.json COMPARE_OUT=slam_out/step2/compare_step2_test.json \
    python -u -m models.compare_mp slam_out/step2/eval_v6_step2test.json > slam_out/step2/compare_step2_test.log 2>&1
unset KIROSHI_MP_CSI
python -u -m models.presence_hidden_eval step2_test > slam_out/step2/presence_hidden.log 2>&1
log "rule B tests done"
echo STEP2_CHAIN_DONE >> $P
