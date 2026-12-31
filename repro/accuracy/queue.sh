#!/bin/bash
# usage: queue.sh <jobs file>   (run from the folder that holds repo/ and guarded.sh)
# Each line of the jobs file: <name> <VAR=value ...> <script>, e.g.
#   breakfast_upstream GPUS=2,3,4,5 METHOD=upstream CODE=/x/upstream BS=9 repo/repro/baselines/train_breakfast.sh
# Runs the lines in order, skipping names whose status already says EXIT 0. Before each one, its GPUs must show no
# process, <=50 MiB and 0% on two checks a minute apart (guarded.sh checks once more and watches them during the
# run); otherwise it waits 15 minutes and checks again. A job that does not exit 0 stops the queue.
# With SHARED_FREE_MIB set (shared GPUs), only guarded.sh's free-memory check gates each launch.
J=$1; LOGDIR=${LOGDIR:-$PWD/logs}; mkdir -p $LOGDIR
idle() {
  [ -n "$SHARED_FREE_MIB" ] && return 0
  for i in ${1//,/ }; do
    read mem util <<<$(nvidia-smi -i $i --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
    [ "$mem" -le 50 ] && [ "$util" -eq 0 ] || return 1
  done
  ! nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -qF -f <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g=",$1," 'index(g, ","$1",") {print $2}')
}
while read -r name rest; do
  [ -z "$name" ] || [[ $name == \#* ]] && continue
  grep -q '^EXIT 0' $LOGDIR/$name.status 2>/dev/null && continue
  gpus=$(grep -o 'GPUS=[0-9,]*' <<<"$rest" | cut -d= -f2)
  # guarded.sh returns 1 when the GPUs are busy at launch, 2 when it stopped the job for another user's process
  until idle $gpus && sleep 60 && idle $gpus && env ${rest% *} LOGDIR=$LOGDIR ./guarded.sh $name bash ${rest##* } < /dev/null; do
    echo "$(date -Is) $name waiting for GPUs $gpus" >> $LOGDIR/queue.log; sleep 900
  done
  echo "$(date -Is) $name: $(tail -1 $LOGDIR/$name.status)" >> $LOGDIR/queue.log
  grep -q '^EXIT 0' $LOGDIR/$name.status || { echo "$(date -Is) stopping: $name failed" >> $LOGDIR/queue.log; exit 1; }
done < $J
echo "$(date -Is) queue done" >> $LOGDIR/queue.log
