#!/bin/bash
# (12-10 user "1,2") upload private dataset r5lprod, wait until ready, then push the d24m3pi-r5l smoke (--no_submit)
cd /home/ri/Dev/CASMI; KG=.venv/bin/kaggle
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }
stamp "upload start"; $KG datasets create -p /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/kaggle_e2e_dreams08b_r5lprod 2>&1 | tail -3
for i in $(seq 1 120); do s=$($KG datasets status wuliaokaola/casmi26-e2e-dreams08b-r5lprod 2>&1); stamp "status $s"; echo "$s" | grep -qi ready && break; echo "$s" | grep -qi error && { stamp STOP; exit 1; }; sleep 60; done
echo "$s" | grep -qi ready || { stamp "STOP: not ready"; exit 1; }
stamp "push smoke"
.venv/bin/python ms2smiles/kaggle_smoke_submit.py /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/kaggle_tt/nb_e2e_d24m3pi_r5l wuliaokaola/casmi26-e2e-d24m3pi-r5l "smoke only" --no_submit   '--expect=r5lprod model copied in .*5d189d43' '--expect=r5l votes: [1-9]' '--expect=r5l top-up sampling done' '--expect=r5l log P \(HF\): [1-9]' '--expect=LPR_W \(r5l\) 1.5' --queue_h=24
stamp "done"
