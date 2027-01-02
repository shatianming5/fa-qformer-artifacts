#!/bin/bash
# Captioning on the owner-approved short schedule (docs/accuracy.md): STEPS optimizer steps at effective batch 128 with
# runner_iter (10 inner epochs, so the recipe's per-epoch cosine is compressed to the run), no val, then one eval-only
# pass on test with the final checkpoint. Both methods get the same STEPS, warmup, LR and effective batch.
# usage: TASK=msvd_cap METHOD=fa_qformer GPU=7 BS=4 NEED=38000 FRAMES=<dir> ANN=<dir> OUT=<dir> S=<env root> \
#        [CODE=<upstream clone>] [ANN_EVAL=<dir with a per-video cap_test.json>] [EVAL_SPLIT=val] bash repro/accuracy/caption_short.sh
set -u
: "${TASK:?}" "${METHOD:?}" "${GPU:?}" "${BS:?}" "${NEED:?}" "${FRAMES:?}" "${ANN:?}" "${OUT:?}" "${S:?}"
HERE=$(cd "$(dirname "$0")" && pwd)
STEPS=${STEPS:-200}
ACC=$((128 / BS)); MI=$((STEPS * ACC)); IPE=$((MI / 10))
# warmup: 4 optimizer steps (512 videos), the recipe's 9000-video warmup scaled by 200/3810 (MSVD) and rounded up
WU=$((512 / BS))
mkdir -p "$OUT"; ST=$OUT/status.txt
# wait for the card (free memory re-checked right before launch; others' processes are never touched)
until free=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits) && [ "$free" -ge "$NEED" ]; do
  echo "BUSY gpu $GPU free $free < $NEED $(date -Iseconds)" > "$ST"; sleep 900
done
echo "RUNNING $(date -Iseconds) gpu $GPU free $free bs $BS x $ACC steps $STEPS" > "$ST"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv -i "$GPU" > "$OUT/cotenants_at_launch.txt"
# keep only the newest checkpoint_<iters>.pth (each is ~2.5 GB)
( while sleep 300; do for d in "$OUT"/train/*/*/train/*/; do
    ls -t "$d"checkpoint_[0-9]*.pth 2>/dev/null | tail -n +2 | xargs -r rm -f; done; done ) &
CLEAN=$!
env S="$S" TASK="$TASK" METHOD="$METHOD" GPUS="$GPU" BS="$BS" ACCUM="$ACC" WARMUP="$WU" PORT="${PORT:-34941}" \
  FRAMES="$FRAMES" ANN="$ANN" OUT="$OUT/train" ${CODE:+CODE=$CODE} ${REPO_SHA:+REPO_SHA=$REPO_SHA} \
  EXTRA="run.runner runner_iter run.max_iters $MI run.iters_per_inner_epoch $IPE run.valid_splits [] run.test_splits []" \
  bash "$HERE/train.sh" > "$OUT/train.out" 2>&1
rc=$?; kill $CLEAN
[ $rc = 0 ] || { echo "EXIT $rc train $(date -Iseconds)" >> "$ST"; exit $rc; }
ck=$(ls "$OUT"/train/*/*/train/*/checkpoint_$MI.pth) || { echo "EXIT 4 no checkpoint_$MI.pth" >> "$ST"; exit 4; }
# the fork's evaluate() walks valid_splits, upstream's walks test_splits; either way test is scored once, on $ck
# EVAL_SPLIT (default test): YouCook2 scores val, as its recipe does (its test split has no captions)
ES=${EVAL_SPLIT:-test}
if [ "$METHOD" = upstream ]; then SP="run.valid_splits [] run.test_splits ['$ES']"; else SP="run.valid_splits ['$ES'] run.test_splits []"; fi
env S="$S" TASK="$TASK" METHOD="$METHOD" GPUS="$GPU" BS="$BS" PORT="${PORT:-34941}" FRAMES="$FRAMES" ANN="${ANN_EVAL:-$ANN}" \
  OUT="$OUT/eval" ${CODE:+CODE=$CODE} ${REPO_SHA:+REPO_SHA=$REPO_SHA} \
  EXTRA="run.evaluate True model.load_finetuned True model.finetuned $ck $SP" \
  bash "$HERE/train.sh" > "$OUT/eval.out" 2>&1
rc=$?
find "$OUT/eval" -name 'checkpoint_best.pth' -delete  # the fork's eval-only pass saves a copy of the loaded weights
echo "EXIT $rc $(date -Iseconds)" >> "$ST"; exit $rc
