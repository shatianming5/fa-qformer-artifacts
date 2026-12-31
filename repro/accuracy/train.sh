#!/bin/bash
# One accuracy run (docs/accuracy.md): TASK's recipe from code/gpu-67/run_scripts/<task>/train*.sh (frames, memory bank,
# lr, epochs, beams, eval splits) with METHOD's Q-Former attention, then the val/test metrics LAVIS writes to $OUT.
# usage: TASK=msvd_qa METHOD=fa_qformer GPUS=0,1,2,3 BS=18 ACCUM=1 FRAMES=<dir> bash repro/accuracy/train.sh
#   TASK: msvd_qa | msvd_cap | msrvtt_qa | msrvtt_cap | activitynet_qa | youcook2_cap | lvu_<genre|director|...>
#         (Breakfast: repro/baselines/train_breakfast.sh)
#   METHOD: fa_qformer | dense | performer | ... (docs/baselines.md), or upstream with CODE=<boheumd/MA-LMM clone>
#   FRAMES: one folder of frame%06d.jpg per video (repro/accuracy/extract.sh); ANN: annotations for them
#           (prepare_annotations.py). The caption ground truth and the QA answer list come from $CODE/data
#           (cache_root), so an upstream clone needs code/gpu-67/data there.
#   Effective batch = GPUs x BS x ACCUM; WARMUP (iterations, epoch 0 only) defaults to 9000 / (GPUs x BS), the
#   videos the 1000 steps of the 9 x batch-1 recipes warm up over. LVU: 4000 / (GPUs x BS) (its recipe is 4 x batch 1, effective batch 4). EXTRA: more --options; OUT: output folder.
set -eo pipefail
: "${TASK:?set TASK}" "${METHOD:?set METHOD}" "${FRAMES:?set FRAMES}" "${OUT:?set OUT}"
S=${S:-/mnt/HDD3_2TB/zechuan/faq_acc}
CODE=$(realpath ${CODE:-$(dirname $0)/../../code/gpu-67})
GPUS=${GPUS:-0}
NPROC=$(tr ',' '\n' <<<"$GPUS" | wc -l)
BS=${BS:-1}
# cfg  builder  frames  memory-bank  lr  epochs  annotation-prefix   (run_scripts/<task>/train*.sh)
# The recipes list test in valid_splits, so the best epoch could be picked on test; here val picks it and test is
# scored once, on that checkpoint.
case $TASK in
  msvd_qa)        R=(qa_msvd msvd_qa 20 10 1e-4 5 qa_);;
  msrvtt_qa)      R=(qa_msrvtt msrvtt_qa 20 10 1e-4 5 qa_);;
  activitynet_qa) R=(qa_activitynet activitynet_qa 20 10 1e-4 5 qa_);;
  msvd_cap)       R=(cap_msvd msvd_caption 80 40 1e-5 10 cap_);;
  msrvtt_cap)     R=(cap_msrvtt msrvtt_caption 80 40 1e-5 10 cap_);;
  youcook2_cap)   R=(cap_youcook2 youcook2_caption 80 40 1e-4 10 cap_);;
  lvu_*)          R=(cls_lvu lvu_cls 100 20 1e-4 50 ""); W0=4000  # run_scripts/lvu/train.sh: 4 GPUs x batch 1, history 100, stride 20
                  EXTRA="datasets.lvu_cls.task ${TASK#lvu_} datasets.lvu_cls.history 100 datasets.lvu_cls.stride 20 $EXTRA";;
  *) echo "unknown TASK $TASK"; exit 1;;
esac
mkdir -p $OUT
# ANN: annotations rebuilt for the frames on disk (prepare_annotations.py); default: the originals in $CODE/data
[ -n "$ANN" ] && for s in train val test; do EXTRA="datasets.${R[1]}.build_info.annotations.$s.storage $ANN/${R[6]}$s.json $EXTRA"; done
export PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=$GPUS TORCH_HOME=$S/weights/torch HF_HOME=$S/weights/hf
export HF_HUB_OFFLINE=1  # bert-base-uncased comes from the $HF_HOME cache; no network, no token
export PYTHONPATH=${PDEPS:-}  # performer-pytorch for METHOD=performer
export PATH=$S/jre/bin:$PATH  # java for the caption metrics (pycocoevalcap: tokenizer, METEOR, SPICE)
cd $CODE
{ echo "repo sha: ${REPO_SHA:-$(git rev-parse HEAD)}"; echo "host: $(hostname) gpus: $GPUS"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader -i $GPUS; } | tee $OUT/command.txt
ATTN=(model.use_triton_kernel True model.qformer_attn_type $METHOD)
# as boheumd/MA-LMM run_scripts do: its config.py and train.py each append _malmm, and this option undoes the first
[ "$METHOD" = upstream ] && ATTN=(model.arch blip2_vicuna_instruct)
CMD=($S/env/py310/bin/python -m torch.distributed.run --nproc_per_node=$NPROC --master_port=${PORT:-34681} train.py
  --cfg-path lavis/projects/malmm/${R[0]}.yaml
  --options
  model.llm_model $S/weights/vicuna-7b-v1.1
  model.num_query_token 32 model.vit_precision fp16 model.freeze_vit True
  model.memory_bank_length ${R[3]} model.num_frames ${R[2]} "${ATTN[@]}"
  datasets.${R[1]}.build_info.videos.storage $FRAMES
  run.init_lr ${R[4]} run.max_epoch ${EPOCHS:-${R[5]}} run.num_beams 5 run.valid_splits "['val']" run.test_splits "['test']" run.report_metric True
  run.batch_size_train $BS run.batch_size_eval ${BS_EVAL:-$BS} run.accum_grad_iters ${ACCUM:-1}
  run.warmup_steps ${WARMUP:-$((${W0:-9000} / (NPROC * BS)))} run.num_workers 8 run.seed 42 run.log_freq 50
  run.prefix train run.output_dir $OUT $EXTRA)
echo "${CMD[*]}" >> $OUT/command.txt
"${CMD[@]}" 2>&1 | tee $OUT/train.log
