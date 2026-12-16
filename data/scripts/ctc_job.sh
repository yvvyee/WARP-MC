#!/bin/bash
: "${WARPMC_CTC:?set WARPMC_CTC: CTC directory (orig/yuv, orig/cfg, vtm/ra_orig)}"
: "${WARPMC_DEV:?set WARPMC_DEV: work root that holds the VTM trees and run directories}"
# yvvyee: VTM-23.8 CTC 시험 집합 1건. 인자: mode(dump|encdump) class name qp rate
# dump   : ~/dataset/CTC/vtm/ra_orig 의 기존 23.8 비트스트림을 복호 덤프 (Class A, B)
# encdump: 순정 VTM-23.8 로 RA 33 프레임 부호화 후 복호 덤프 (Class C, D)
B=$WARPMC_DEV/oracle_runs/ctc23; C=$WARPMC_CTC
DEC=$WARPMC_DEV/VTM-11.0_oracle/bin/umake/gcc-11.4/x86_64/release/DecoderApp
ENC=$WARPMC_DEV/VTM-23.8/bin/umake/gcc-11.4/x86_64/release/EncoderApp
mode=$1; cls=$2; n=$3; q=$4; rate=$5
bd=8; case "$n" in *10bit*) bd=10;; esac
tag=${cls}_${n}_q$q
if [ $mode = dump ]; then
  bin=$C/vtm/ra_orig/QP$q/bin/$n.bin
else
  bin=$B/bin/$tag.bin
  if [ ! -s $bin ]; then
    pc=$C/orig/cfg/$n.cfg
    $ENC -c $WARPMC_DEV/VTM-23.8/cfg/encoder_randomaccess_vtm.cfg -c $pc -i $C/orig/yuv/$n.yuv -q $q -f 33 -b $bin -o /dev/null > $B/log/enc_$tag.log 2>&1 || { echo "fail enc $tag"; exit 1; }
  fi
fi
VTM_DUMP_OUT=$B/dump/$tag.dmp VTM_DUMP_ORIG=$C/orig/yuv/$n.yuv VTM_DUMP_INBD=$bd VTM_DUMP_RATE=$rate \
  $DEC -b $bin -d 10 > $B/log/dec_$tag.log 2>&1 || { echo "fail dec $tag"; exit 1; }
echo "done $tag $(grep -o 'records [0-9]*' $B/log/dec_$tag.log)"
