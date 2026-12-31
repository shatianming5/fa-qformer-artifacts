#!/bin/bash
# usage: ROW=<row> [EPOCHS=5] <train_breakfast.sh variables> bash repro/accuracy/ablation.sh
# One row of Table 6 or of the redesigned Table 7 on Breakfast (a substitute for LVU), with the full model's options
# otherwise: w=32, l=8, d=8, block 16, k=4 (Qformer.py). EPOCHS shortens the 20-epoch schedule (label it in tables).
#   Table 6: dense full a1_G a2_L a3_S a4_GL a5_GS a6_LS a7_fixed_gate a8_random_blocks  (G=cmp compressed/Global, L=win sliding/Local, S=slc selected/Salient; paper Sec. 3.1)
#   Table 7: ld4 ld16 (l=d), k2 k8 (block 16), w16 w64; the defaults (l=d=8, k=4, w=32) are row "full"
set -eo pipefail
o=model.qformer_attn_options
METHOD=fa_qformer
case $ROW in
  dense) METHOD=dense; X="";;
  full) X="";;
  a1_G) X="$o.pathways cmp";;
  a2_L) X="$o.pathways win";;
  a3_S) X="$o.pathways slc";;
  a4_GL) X="$o.pathways cmp,win";;
  a5_GS) X="$o.pathways cmp,slc";;
  a6_LS) X="$o.pathways slc,win";;
  a7_fixed_gate) X="$o.fixed_gates True";;
  a8_random_blocks) X="$o.random_selection True";;
  ld4) X="$o.compress_block_size 4 $o.compress_block_sliding_stride 4";;
  ld16) X="$o.compress_block_size 16 $o.compress_block_sliding_stride 16";;
  k2) X="$o.num_selected_blocks 2";;
  k8) X="$o.num_selected_blocks 8";;
  w16) X="$o.sliding_window_size 16";;
  w64) X="$o.sliding_window_size 64";;
  *) echo "unknown ROW $ROW" >&2; exit 1;;
esac
METHOD=$METHOD EXTRA="$X run.max_epoch ${EPOCHS:-5} $EXTRA" exec bash "$(dirname "$0")/../baselines/train_breakfast.sh"
