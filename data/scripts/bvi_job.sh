#!/bin/bash
: "${WARPMC_BVI:?set WARPMC_BVI: directory of the BVI-DVC source YUV files}"
: "${WARPMC_DEV:?set WARPMC_DEV: work root that holds the VTM trees and run directories}"
# yvvyee: BVI-DVC orig 1건 — VTM-23.8 RA 33프레임 부호화 후 VTM-11 덤프 디코더로 덤프. 인자: file qp rate
O=$WARPMC_BVI; B=$WARPMC_DEV/oracle_runs/bvi_orig
E=$WARPMC_DEV/VTM-23.8/bin/umake/gcc-11.4/x86_64/release/EncoderApp
DEC=$WARPMC_DEV/VTM-11.0_oracle/bin/umake/gcc-11.4/x86_64/release/DecoderApp
f=$1; q=$2; rate=$3; n=${f%.yuv}; tag=QP${q}_$n
wh=$(echo $f | grep -oE '[0-9]+x[0-9]+'); w=${wh%x*}; h=${wh#*x}; fr=$(echo $f | grep -oE '[0-9]+fps' | tr -d fps)
if [ ! -s $B/bin/$tag.bin ] || ! grep -q "finished @" $B/log/enc_$tag.log 2>/dev/null; then
  $E -c $WARPMC_DEV/VTM-23.8/cfg/encoder_randomaccess_vtm.cfg -i $O/$f -wdt $w -hgt $h -fr $fr --InputBitDepth=10 --InternalBitDepth=10 \
     -q $q -f 33 -b $B/bin/$tag.bin -o /dev/null > $B/log/enc_$tag.log 2>&1 || { echo "fail enc $tag"; exit 1; }
fi
VTM_DUMP_OUT=$B/dump/$tag.dmp VTM_DUMP_ORIG=$O/$f VTM_DUMP_INBD=10 VTM_DUMP_RATE=$rate \
  $DEC -b $B/bin/$tag.bin -d 10 > $B/log/dec_$tag.log 2>&1 || { echo "fail dec $tag"; exit 1; }
echo "done $tag $(grep -o 'records [0-9]*' $B/log/dec_$tag.log)"
