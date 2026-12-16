#!/bin/bash
: "${WARPMC_CTC:?set WARPMC_CTC: CTC directory (orig/yuv, orig/cfg, vtm/ra_orig)}"
: "${WARPMC_DEV:?set WARPMC_DEV: work root that holds the VTM trees and run directories}"
# 인자: class cfgname yuvbase qp
R=$WARPMC_DEV/oracle_runs/stage2
B=$WARPMC_DEV/VTM-11.0_oracle/bin/umake/gcc-13.3/x86_64/release/EncoderApp
C=$WARPMC_DEV/VTM-11.0_oracle/cfg
tag="$1_$2_q$4"
[ -f "$R/out/$tag.txt.bin" ] && exit 0
VTM_ORACLE_OUT=$R/out/$tag.txt VTM_ORACLE_LAM=1e-2 VTM_ORACLE_MINPER=100 \
  $B -c $C/encoder_randomaccess_vtm.cfg -c $C/per-sequence/$2.cfg -i $WARPMC_CTC/orig/yuv/$3.yuv \
  -q $4 -f 33 -b $R/out/$tag.bin -o /dev/null > $R/log/$tag.log 2>&1
echo "done $tag $?"
