#!/bin/bash
# GPU0: after the 1k chain, rerun Performer 1k (the first one overlapped with a stray job), then 10k / 32k
cd /mnt/HDD2_4TB/zechuan/faq_baselines
tail --pid=2745731 -f /dev/null
mv logs/1k_performer.log logs/1k_performer_overlapped.log
PYTHONNOUSERSITE=1 PYTHONPATH=/mnt/HDD2_4TB/zechuan/faq_baselines/pdeps CUDA_VISIBLE_DEVICES=0 TORCH_HOME=/mnt/HDD2_4TB/zechuan/faq_smoke/weights/torch HF_HOME=/mnt/HDD2_4TB/zechuan/faq_smoke/weights/hf HF_HUB_OFFLINE=1 /mnt/HDD2_4TB/zechuan/faq_smoke/env/py310/bin/python -W ignore repo/repro/bench/efficiency.py --code-dir repo/code/gpu-67 --attn performer --llm /mnt/HDD2_4TB/zechuan/faq_smoke/weights/vicuna-7b-v1.1 --frames 1000 --repeat 3 --flops --repo-sha bf3a6e2 --csv /mnt/HDD2_4TB/zechuan/faq_baselines/results/efficiency_1k_4090d.csv > logs/1k_performer.log 2>&1
bash runlong.sh 0 longformer mminference performer
