#!/bin/bash
# FA-QFormer smoke run: run_scripts/breakfast/train.sh model options on 1 GPU, Breakfast subset, 1 epoch (320 steps)
S=/mnt/SSD2_8TB/zechuan/faq_smoke
D=$S/data/breakfast
export PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=${GPU:-2} TORCH_HOME=$S/weights/torch HF_HOME=$S/weights/hf HF_ENDPOINT=https://hf-mirror.com
cd $S/repo/code/gpu-67
git rev-parse HEAD
$S/env/py310/bin/torchrun --nproc_per_node=1 --master_port=${PORT:-34677} train.py \
  --cfg-path lavis/projects/malmm/cls_breakfast.yaml \
  --options \
  model.llm_model $S/weights/vicuna-7b-v1.1 \
  model.vit_precision fp16 model.freeze_vit True \
  model.memory_bank_length 20 model.num_frames 100 model.use_triton_kernel True \
  datasets.breakfast_cls.build_info.annotations.train.storage $D/subset_train.json \
  datasets.breakfast_cls.build_info.annotations.val.storage $D/subset_val.json \
  datasets.breakfast_cls.build_info.annotations.test.storage $D/subset_val.json \
  datasets.breakfast_cls.build_info.videos.storage $D/frames \
  run.init_lr 1e-4 run.max_epoch 1 run.accum_grad_iters 8 run.num_workers 8 \
  run.log_freq 10 run.prefix train run.seed 42 run.output_dir $S/runs/smoke_fixed
