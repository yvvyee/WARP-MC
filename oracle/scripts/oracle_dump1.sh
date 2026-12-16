#!/bin/bash
: "${WARPMC_CTC:?set WARPMC_CTC: CTC directory (orig/yuv, orig/cfg, vtm/ra_orig)}"
: "${WARPMC_DEV:?set WARPMC_DEV: work root that holds the VTM trees and run directories}"
# 인자: class cfgname yuvbase qp
R=$WARPMC_DEV/oracle_runs/stage2
D=$WARPMC_DEV/VTM-11.0_oracle/bin/umake/gcc-13.3/x86_64/release/DecoderApp
tag="$1_$2_q$4"; bd=8; case "$3" in *10bit*) bd=10;; esac
VTM_DUMP_OUT=$R/dump/$tag.dmp VTM_DUMP_ORIG=$WARPMC_CTC/orig/yuv/$3.yuv VTM_DUMP_INBD=$bd VTM_DUMP_RATE=16 \
  $D -b $R/out/$tag.bin -d 10 > $R/dump/$tag.log 2>&1
echo "done $tag $? $(grep -o 'records [0-9]*' $R/dump/$tag.log)"
