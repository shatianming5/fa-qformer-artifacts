#!/bin/bash
# usage: GPUS=2,3 guarded.sh <name> <command...>
# Launches only if every GPU in $GPUS has no process and <=50 MiB, 0% util; then every 60 s stops the job
# if a process that is not ours shows up on one of them. Writes $LOGDIR/<name>.{log,status}.
# SHARED_FREE_MIB=<n>: for a GPU shared with others (owner-approved): launch only if every GPU has >= n MiB free,
# and never stop for other users' processes. A job that fails (e.g. OOM because a co-tenant grew) is not retried.
NAME=$1; shift
LOGDIR=${LOGDIR:-$PWD/logs}; mkdir -p $LOGDIR
uuids() { nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g=",$GPUS," 'index(g, ","$1",") {print $2}'; }
U=$(uuids)
if [ -n "$SHARED_FREE_MIB" ]; then
  for i in ${GPUS//,/ }; do
    free=$(nvidia-smi -i $i --query-gpu=memory.free --format=csv,noheader,nounits)
    [ "$free" -ge "$SHARED_FREE_MIB" ] || { echo "BUSY gpu $i free $free < $SHARED_FREE_MIB MiB" > $LOGDIR/$NAME.status; exit 1; }
  done
else
for i in ${GPUS//,/ }; do
  read mem util <<<$(nvidia-smi -i $i --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
  if [ "$mem" -gt 50 ] || [ "$util" -gt 0 ]; then echo "BUSY gpu $i mem $mem util $util" > $LOGDIR/$NAME.status; exit 1; fi
done
if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -qF "$U"; then echo "BUSY process on $GPUS" > $LOGDIR/$NAME.status; exit 1; fi
fi
echo "RUNNING $(date -Is) gpus $GPUS${SHARED_FREE_MIB:+ shared}" > $LOGDIR/$NAME.status
setsid "$@" > $LOGDIR/$NAME.log 2>&1 &
PG=$!
# ours if the job started it (torch.distributed.run puts its workers in new sessions, so walk the parents)
ours() { local p=$1; while [ -n "$p" ] && [ "$p" -gt 1 ]; do [ "$p" = "$PG" ] && return 0; p=$(ps -o ppid= -p $p | tr -d ' '); done; return 1; }
while [ -z "$SHARED_FREE_MIB" ] && kill -0 $PG 2>/dev/null; do
  sleep 60
  for pid in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep -F "$U" | awk -F', ' '{print $2}'); do
    ours $pid && continue
    ps -p $pid >/dev/null 2>&1 || continue
    echo "FOREIGN pid $pid ($(ps -o user=,cmd= -p $pid | cut -c1-120)) on $GPUS at $(date -Is); stopping" >> $LOGDIR/$NAME.status
    pkill -TERM -s $PG; pkill -TERM -f "master_port=${PORT:-34681}"; sleep 30; for q in $(pgrep -s $PG); do kill -KILL $q; done
    exit 2
  done
done
wait $PG; rc=$?
echo "EXIT $rc $(date -Is)" >> $LOGDIR/$NAME.status
