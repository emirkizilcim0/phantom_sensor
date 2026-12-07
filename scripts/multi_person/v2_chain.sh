#!/bin/bash
# 6 Dec evening, round 2: fine-tune the multi-person networks with the extra always-harsh training builds (t1).
# Starts when every t1 build exists OR slam_out/mp_v2/GO exists (then with the t1 builds made so far).
# Writes only to slam_out/mp_v2/ (the installed v1 networks are never touched). Each training keeps its best
# validation checkpoint, and step 0 = the v1 weights, so v2 can only equal or beat v1 on validation.
cd "/c/Users/Emir/Desktop/Capstone Project/project/kiroshi_optics"
P=slam_out/day.progress
log() { echo "$1 $(date +%H:%M)" >> $P; }
mkdir -p slam_out/mp_v2
until grep -q T1_BUILDS_DONE slam_out/build_mp_t1.log 2>/dev/null || [ -f slam_out/mp_v2/GO ]; do sleep 20; done
log "v2: start with $(ls /d/kiroshi_cache/mp/lidar_*_t1.npz | wc -l) t1 builds"
python -u -m models.multi_person_nets train-presence --resume slam_out/presence_mp.pt --steps 1200 --lr 2e-4 \
    --checkpoint slam_out/mp_v2/presence_mp.pt > slam_out/mp_v2/presence_train.log 2>&1 || { log "v2 presence FAILED"; exit 1; }
log "v2 presence: $(tail -1 slam_out/mp_v2/presence_train.log | cut -c1-110)"
python -u -m models.multi_person_nets train-localization --resume slam_out/localization_mp.pt --steps 1600 --lr 3e-4 \
    --checkpoint slam_out/mp_v2/localization_mp.pt > slam_out/mp_v2/localization_train.log 2>&1 || { log "v2 localization FAILED"; exit 1; }
log "v2 localization: $(tail -1 slam_out/mp_v2/localization_train.log | cut -c1-110)"
python -u -m models.multi_person_nets train-fusion --steps 2000 --fusion-missions 80 \
    --presence-ck slam_out/mp_v2/presence_mp.pt --localization-ck slam_out/mp_v2/localization_mp.pt \
    --fusion-out slam_out/mp_v2/fusion_mp.pt > slam_out/mp_v2/fusion_train.log 2>&1 || { log "v2 fusion FAILED"; exit 1; }
log "v2 fusion: $(tail -1 slam_out/mp_v2/fusion_train.log | cut -c1-110)"
echo V2_TRAINED
