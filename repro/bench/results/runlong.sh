#!/bin/bash
# usage: runlong.sh GPU METHOD...
B=/mnt/HDD2_4TB/zechuan/faq_baselines S=/mnt/HDD2_4TB/zechuan/faq_smoke
cd $B; G=$1; shift
for m in "$@"; do
  if [ $m = upstream ]; then CD=$B/upstream; else CD=repo/code/gpu-67; fi
  PYTHONNOUSERSITE=1 PYTHONPATH=$B/pdeps CUDA_VISIBLE_DEVICES=$G TORCH_HOME=$S/weights/torch HF_HOME=$S/weights/hf HF_HUB_OFFLINE=1     $S/env/py310/bin/python -W ignore repo/repro/bench/efficiency.py --code-dir $CD --attn $m --llm $S/weights/vicuna-7b-v1.1     --frames 10000 32000 --repeat 1 --repo-sha bf3a6e2 --csv $B/results/efficiency_long_4090d.csv > $B/logs/long_$m.log 2>&1
done
