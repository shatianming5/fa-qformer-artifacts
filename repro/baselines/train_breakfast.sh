#!/bin/bash
# Breakfast with one Q-Former attention: the model and run options of run_scripts/breakfast/train.sh (20 epochs, accum 8,
# 100 frames, memory bank 20, lr 1e-4), with model.qformer_attn_type=$METHOD; eval on val (the yaml's test split is val).
# usage: METHOD=performer GPUS=0,1 bash repro/baselines/train_breakfast.sh
#   METHOD: fa_qformer | dense | performer | longformer | seer | mminference (docs/baselines.md),
#           or upstream with CODE=<boheumd/MA-LMM clone> (takes no attention options)
#   S: a faq_smoke setup (env, weights); D: Breakfast with all train/val frames, extracted as repro/smoke/extract_frames.sh
#   does for the subset, but from code/gpu-67/data/breakfast/annotation/{train,val}.json
# The paper's 9 GPUs become ${GPUS}; accum 8 per GPU as in train.sh, so fewer GPUs means a smaller effective batch
# (9 x 8 = 72 there): set ACCUM to keep 72 (e.g. ACCUM=36 with 2 GPUs), or BS and ACCUM (e.g. 3 GPUs, BS=12 ACCUM=2).
# The lr warmup counts iterations and only runs in epoch 0: WARMUP=$((9000 / (GPUs x BS))) warms up over the same
# number of videos as the 1000 steps of 9 GPUs x batch 1.
# EXTRA: more --options, e.g. "model.qformer_attn_options.pathways cmp,win"; OUT: the output folder.
set -eo pipefail
: "${METHOD:?set METHOD}"
S=${S:-/mnt/SSD2_8TB/zechuan/faq_smoke}
D=${D:-$S/data/breakfast_full}
B=${B:-/mnt/SSD2_8TB/zechuan/faq_baselines}
CODE=${CODE:-$(dirname $0)/../../code/gpu-67}
GPUS=${GPUS:-0}
NPROC=$(tr ',' '\n' <<<"$GPUS" | wc -l)
OUT=${OUT:-$B/runs/breakfast_$METHOD}
mkdir -p $OUT
export PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=$GPUS TORCH_HOME=$S/weights/torch HF_HOME=$S/weights/hf
export HF_HUB_OFFLINE=1  # bert-base-uncased comes from the $HF_HOME cache; no network, no token
export PYTHONPATH=$B/pdeps  # performer-pytorch 1.1.4
cd $CODE
{ echo "repo sha: ${REPO_SHA:-$(git rev-parse HEAD)}"; echo "host: $(hostname) gpus: $GPUS"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader -i $GPUS; } | tee $OUT/command.txt
ATTN=(model.use_triton_kernel True model.qformer_attn_type $METHOD)
# as boheumd/MA-LMM run_scripts do: its config.py and train.py each append _malmm, and this option undoes the first
[ "$METHOD" = upstream ] && ATTN=(model.arch blip2_vicuna_instruct)
CMD=($S/env/py310/bin/python -m torch.distributed.run --nproc_per_node=$NPROC --master_port=${PORT:-34681} train.py
  --cfg-path lavis/projects/malmm/cls_breakfast.yaml
  --options
  model.llm_model $S/weights/vicuna-7b-v1.1
  model.num_query_token 32 model.vit_precision fp16 model.freeze_vit True
  model.memory_bank_length 20 model.num_frames 100 "${ATTN[@]}"
  datasets.breakfast_cls.build_info.annotations.train.storage $D/train.json
  datasets.breakfast_cls.build_info.annotations.val.storage $D/val.json
  datasets.breakfast_cls.build_info.annotations.test.storage $D/val.json
  datasets.breakfast_cls.build_info.videos.storage $D/frames
  run.init_lr 1e-4 run.max_epoch 20 run.num_beams 5 run.batch_size_train ${BS:-1} run.batch_size_eval ${BS_EVAL:-1}
  run.accum_grad_iters ${ACCUM:-8} run.warmup_steps ${WARMUP:-1000} run.num_workers 8 run.seed 42 run.log_freq 10
  run.prefix train run.output_dir $OUT $EXTRA)
echo "${CMD[*]}" >> $OUT/command.txt
"${CMD[@]}" 2>&1 | tee $OUT/train.log
