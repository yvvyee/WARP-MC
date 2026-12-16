#!/bin/bash
: "${WARPMC_DEV:?set WARPMC_DEV: work root that holds the VTM trees and run directories}"
# yvvyee: 12-14 block statistics for anchor and model bitstreams (classes given as argument), tracing decoders under stat/.
# usage: blockstat_run.sh "B C D" [PAR=50]
set -u
D=$WARPMC_DEV; S=$D/stat; C=$D/c2s; OUT=$S/out; mkdir -p $OUT $S/fifo
CLASSES=${1:-"B C D"}; PAR=${2:-50}
export D S C OUT VTM_NNINTERP_DIR=$D/c4/export_tile_c16 VTM_NNINTERP_THREADS=1
one() {
  mode=$1; cfg=$2; name=$3
  tag=${mode}_${cfg}_${name}; res=$OUT/$tag.txt
  [ -s "$res" ] && return 0
  ff=$S/fifo/$tag; [ -p "$ff" ] || mkfifo "$ff"
  python3 $S/blockstat_agg.py "$ff" "$mode $cfg $name" > $res.tmp &
  if [ "$mode" = model ]; then
    VTM_NNINTERP_PROXY=1 $S/VTM-23.8_nn_gpu_proxy_trace/bin/DecoderAppStatic -b $C/model_proxy/$cfg/$name.bin --TraceFile="$ff" --TraceRule="D_BLOCK_STATISTICS_CODED:poc>=0" -d 10 > $OUT/$tag.dec.log 2>&1
  else
    $S/VTM-23.8_trace/bin/DecoderAppStatic -b $C/anchor/$cfg/$name.bin --TraceFile="$ff" --TraceRule="D_BLOCK_STATISTICS_CODED:poc>=0" -d 10 > $OUT/$tag.dec.log 2>&1
  fi
  rc=$?; wait
  if [ $rc -eq 0 ] && ! grep -qi "error" $OUT/$tag.dec.log; then mv $res.tmp $res; echo "done $tag $(date '+%m-%d_%H:%M')"; else echo "FAIL $tag rc=$rc"; fi
  rm -f "$ff"
}
export -f one
for cls in $CLASSES; do for cfg in RA LDB; do for b in $C/model_proxy/$cfg/${cls}_*.bin; do n=$(basename $b .bin); for mode in model anchor; do echo "$mode $cfg $n"; done; done; done; done | sort -t_ -k1,1 | xargs -P $PAR -L 1 bash -c 'one "$@"' _ >> $S/run.log 2>&1
echo "BLOCKSTAT [$CLASSES] DONE $(date '+%m-%d_%H:%M')" >> $S/run.log
