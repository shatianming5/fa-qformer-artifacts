#!/bin/bash
# usage: extract.sh <videos dir> <frames dir> [parallel]
# frames/<video name without extension>/frame%06d.jpg with the settings of code/gpu-67/data/extract_frames.py
# (FPS, default 10, height 256); videos that already have frames are skipped, so a rerun resumes.
set -eo pipefail
V=$1; F=$2; mkdir -p $F
ls $V | nice -n 19 xargs -P ${3:-8} -I{} sh -c 'id=$(echo "{}" | sed "s/\.[^.]*$//"); [ -s "$0/$id/frame000001.jpg" ] && exit 0;
  mkdir -p "$0/$id" && ffmpeg -nostdin -loglevel error -i "$1/{}" -vf scale=-1:256 -pix_fmt yuvj422p -q:v 1 -r ${FPS:-10} -y "$0/$id/frame%06d.jpg" || echo "FAILED {}"' $F $V
echo "$(ls $F | wc -l) videos with frames in $F; $(du -sh $F | cut -f1)"
