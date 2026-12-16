#!/bin/bash
# (11-22 user "fpnet训完之后，训0.8b？准备数据" -> "Qwen 预训练从头训" -> "要" (draft the config)) clean 0.8B e2e from the Qwen3.5-0.8B pretrained weights.
# DRAFT — runs only with START=1 (user approval). Steps:
#   0 wait for rows4.sh (PubChem-NP added) "all done" and its rule-15 line "OK train.jsonl"
#   1 small_vocab2 verify on the new rows (no token outside the 871-id vocabulary; data-generation contract / training defaults)
#   2 convert the Qwen base (HF cache snapshot) to small_vocab2 -> e2e_clean_v1/base_sv2 (embedding rows sliced; the spectrum encoder starts random)
#   3 40-step smoke (MAX_STEPS=40, full checkpoints at 20 / 40) -> loss must fall and no error; RESUME TEST: restart from checkpoint-20 with the
#     full state (RESUME_ONLY_MODEL=false) to step 40 -> must report global step 20 and give the same steps 21-40 losses as the uninterrupted run
#   4 full run: train.sh with the original from-scratch recipe (LR 3e-5, 2 epochs, warmup 3 %) + current defaults (fp32 weights + bf16 autocast,
#     GC ON (user 11-22 "开梯度检查点": ~13 GB instead of ~30.6 GB, ~15 % slower), BS 24, lazy tokenisation, padding-free, flash-attn 2), save FULL checkpoints (model + optimizer + scheduler + RNG + step,
#     ~10 GB, SAVE_ONLY_MODEL=false) every 10k steps (~35 min, 2 kept), eval loss every 10k on val_fold0_v3_500 (CE-list prompts)
#   (11-22 user "是否可以中断续训？没有的话，加一下") RE-RUNNING this script resumes automatically from the newest checkpoint in e2e_clean_v1/out
#     with the full state (same LR schedule, data position); the smoke / verify / convert steps are skipped when already done
set -o pipefail; cd /home/ri/Dev/CASMI
[ "$START" = "1" ] || { echo "draft: set START=1 after the user approves"; exit 1; }
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; O=$B/e2e_clean_v1; AP="env CUDA_VISIBLE_DEVICES= /home/ri/Dev/arc26/.venv/bin/python"
QW=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/* | head -1); VAL=work/ms2smiles/val_ab/val_ab_v1_500_instr.jsonl   # (11-22 user) eval loss on eval v4 A/B (clean), was eval v3
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }
trap 'stamp "FAILED at line $LINENO"' ERR; set -e
until grep -q "all done\|FAILED" logs/e2e_clean/rows4.out; do sleep 60; done
grep -q "^OK train.jsonl" logs/e2e_clean/rows4.out || { stamp "rule 15 check not OK -> stop"; exit 1; }
[ -f $O/base_sv2/model.safetensors ] || { stamp "1 small_vocab2 verify"; SMALL_VOCAB_OUT=$B/small_vocab2 SMALL_VOCAB_TOK=$QW taskset -c 8-23 $AP ms2smiles/small_vocab.py verify --workers 8 --data $O/train.jsonl 2>&1 | tail -3; }
stamp "2 convert Qwen base -> small_vocab2"; [ -f $O/base_sv2/model.safetensors ] || SMALL_VOCAB_OUT=$B/small_vocab2 SMALL_VOCAB_TOK=$QW $AP ms2smiles/small_vocab.py convert --ckpt $QW --out $O/base_sv2 2>&1 | tail -2
if [ ! -f $O/smoke_resume.ok ]; then
stamp "3 smoke 40 steps (full checkpoints at 20 / 40)"; MODEL=$O/base_sv2 TRAIN=$O/train.jsonl VAL=$VAL EPOCHS=1 MAX_STEPS=40 LR=3e-5 BS=24 GC=true SAVE_STEPS=20 EVAL_STEPS=100000 \
  SAVE_ONLY_MODEL=false OUT=$O/smoke DTYPE=float32 BF16=true taskset -c 0-7 bash ms2smiles/train.sh > $O/smoke.log 2>&1
C20=$(ls -d $O/smoke/v*/checkpoint-20 | tail -1); stamp "3b resume test from $C20 to step 40"
MODEL=$O/base_sv2 TRAIN=$O/train.jsonl VAL=$VAL EPOCHS=1 MAX_STEPS=40 LR=3e-5 BS=24 GC=true SAVE_STEPS=100000 EVAL_STEPS=100000 \
  SAVE_ONLY_MODEL=false RESUME=$C20 RESUME_ONLY_MODEL=false OUT=$O/smoke_resume DTYPE=float32 BF16=true taskset -c 0-7 bash ms2smiles/train.sh > $O/smoke_resume.log 2>&1
$AP - <<PY
import re
def losses(f):
    out = {}
    for l in open(f, errors='replace'):
        m = re.search(r"'loss': '?([0-9.]+)'?.*?'global_step/max_steps': '(\d+)/", l)
        if m: out[int(m.group(2))] = float(m.group(1))
    return out
a, b = losses('$O/smoke.log'), losses('$O/smoke_resume.log'); common = sorted(k for k in b if k in a and k > 20)
print('uninterrupted', a, '| resumed', b)
ok = bool(common) and min(b) > 20 and all(abs(a[k] - b[k]) <= 0.05 * max(a[k], 1e-6) for k in common)
print('RESUME TEST', 'OK' if ok else 'FAILED', '| resumed run starts after step 20:', bool(b) and min(b) > 20, '| steps compared', common)
open('$O/smoke_resume.ok' if ok else '$O/smoke_resume.failed', 'w').write('ok' if ok else 'failed')
PY
[ -f $O/smoke_resume.ok ] || { stamp "resume test failed -> stop"; exit 1; }
fi
LAST=$( (ls -d $O/out/v*/checkpoint-* 2>/dev/null || true) | awk -F'checkpoint-' '{print $NF" "$0}' | sort -n | tail -1 | cut -d' ' -f2)
if [ -n "$LAST" ]; then stamp "4 full training: RESUME from $LAST (full state)"; RES="RESUME=$LAST RESUME_ONLY_MODEL=false"; else stamp "4 full training (2 epochs) from scratch"; RES=""; fi
env $RES MODEL=$O/base_sv2 TRAIN=$O/train.jsonl VAL=$VAL EPOCHS=2 LR=3e-5 BS=24 GC=true SAVE_STEPS=10000 EVAL_STEPS=10000 SAVE_ONLY_MODEL=false \
  OUT=$O/out DTYPE=float32 BF16=true taskset -c 0-7 bash ms2smiles/train.sh >> $O/train.log 2>&1
stamp "all done"
