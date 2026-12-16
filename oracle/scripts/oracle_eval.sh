#!/bin/bash
: "${WARPMC_DEV:?set WARPMC_DEV: work root that holds the VTM trees and run directories}"
# 사용: eval.sh 이름 bin파일들...  -> eval/이름.txt 와 요약 한 줄씩
R=$WARPMC_DEV/oracle_runs/stage2
B=$WARPMC_DEV/VTM-11.0_oracle/bin/umake/gcc-13.3/x86_64/release/EncoderApp
name=$1; shift
VTM_ORACLE_LAM=${LAM:-1e-2} VTM_ORACLE_MINPER=${MINPER:-100} VTM_ORACLE_EVAL=$R/eval/$name.txt $B "$@" || exit 1
sed -n 4,6p $R/eval/$name.txt | awk -v nm=$name '{c0=$5; printf "%-14s %-9s n=%9.0f vtm%+6.2f | CV A%+6.2f B%+6.2f C%+6.2f D%+6.2f | in A%+6.2f B%+6.2f C%+6.2f D%+6.2f\n",nm,$1,$2,100*($3/c0-1),100*($6/c0-1),100*($7/c0-1),100*($8/c0-1),100*($9/c0-1),100*($11/c0-1),100*($12/c0-1),100*($13/c0-1),100*($14/c0-1)}'
