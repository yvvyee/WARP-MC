#!/bin/bash
: "${WARPMC_DEV:?set WARPMC_DEV: work root that holds the VTM trees and run directories}"
# yvvyee: 부호화 구조 지도 포함 재덤프 1건 (1936 int16). 인자: set(bvi|ctc) bin orig inbd rate out
D=$WARPMC_DEV/VTM-11.0_oracle/bin/umake/gcc-11.4/x86_64/release/DecoderApp
out=$6
[ -s "$out" ] && grep -q records "$out.log" 2>/dev/null && { echo "skip $out"; exit 0; }
VTM_DUMP_OUT=$out VTM_DUMP_CODEMAP=1 VTM_DUMP_ORIG=$3 VTM_DUMP_INBD=$4 VTM_DUMP_RATE=$5 $D -b $2 -d 10 > $out.log 2>&1 || { echo "fail $out"; exit 1; }
echo "done $out $(grep -o "records [0-9]*" $out.log)"
