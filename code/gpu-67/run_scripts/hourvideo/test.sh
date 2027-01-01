#!/bin/bash
# HourVideo dev (official dev_v1.0_annotations.json, text-option questions), eval only: the benchmark has no train split.
# Usage: [CKPT=checkpoint.pth] [GPU=0] [NUM_FRAMES=100|10000|32000] bash run_scripts/hourvideo/test.sh
# Without CKPT the model starts from the InstructBLIP-Vicuna7B weights, as train.sh does.
# max_num_frames grows the frame-position table (zero-initialised) past 120; a checkpoint trained with 120 rows then fails to load.
# S: env and weights (repro/smoke/smoke.sh); D: output of data/extract_frames.py and data/prepare_mcq.py
S=${S:-/mnt/SSD2_8TB/zechuan/faq_smoke}
D=${D:-/mnt/SSD2_8TB/zechuan/faq_datasets/hourvideo}
N=${NUM_FRAMES:-100}
export PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=${GPU:-0} TORCH_HOME=$S/weights/torch HF_HOME=$S/weights/hf HF_ENDPOINT=https://hf-mirror.com
cd "$(dirname "$0")/../.."
git rev-parse HEAD
ckpt=(); [ -n "$CKPT" ] && ckpt=(model.load_finetuned True model.finetuned "$CKPT")
$S/env/py310/bin/python -m torch.distributed.run --nproc_per_node=1 --master_port=${PORT:-34682} train.py \
  --cfg-path lavis/projects/malmm/qa_hourvideo.yaml \
  --options \
  model.llm_model $S/weights/vicuna-7b-v1.1 \
  model.vit_precision fp16 model.freeze_vit True \
  model.memory_bank_length 20 model.num_frames $N model.max_num_frames $(( N > 120 ? N : 120 )) \
  datasets.hourvideo_mcq.num_frames $N \
  datasets.hourvideo_mcq.build_info.annotations.val.storage $D/annotation/val.json \
  datasets.hourvideo_mcq.build_info.annotations.ans2label.storage $D/annotation/ans2label.json \
  datasets.hourvideo_mcq.build_info.videos.storage $D/frames \
  run.num_workers 8 run.seed 42 run.prefix test run.output_dir ${OUT:-$D/runs/f$N} "${ckpt[@]}"
