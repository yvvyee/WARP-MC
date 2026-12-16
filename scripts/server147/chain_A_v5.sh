#!/bin/bash
: "${WARPMC_DEV:?set WARPMC_DEV: work root that holds the VTM trees and run directories}"
# yvvyee: 12-14 서버 재부팅(15:03)으로 끊긴 모델 A1·A2 를 다시 기동한다(사용자 승인 12-14). 완료 13건은 실행기가 건너뛰고 남은 47건을 par 47 로 실행한다.
# 블록 통계 수집(stat/run.log 의 BLOCKSTAT 표지)이 끝난 뒤에 시작해 부호화 시간에 그 부하가 섞이지 않게 한다. post2 는 SKIP_ENCT=1(12-14 결정).
set -u
ROOT=$WARPMC_DEV/c2s; cd $ROOT
until grep -q "^BLOCKSTAT" $WARPMC_DEV/stat/run.log 2>/dev/null; do sleep 60; done
echo "CHAIN_A model A1 A2 restart after reboot $(date "+%m-%d_%H:%M")" >> progress.txt
ONLY=G ./c2s_run_gpu_proxy_A.sh "A1 A2" 60 47 0 "22 27 32 37 42" > run_gpu_proxy_A_r2.log 2>&1
echo "CHAIN_A post2 A1 A2 start $(date "+%m-%d_%H:%M")" >> progress.txt
MODE=model_proxy SKIP_ENCT=1 ./c2s_post2.sh "A1 A2" 30 > post2_model_proxy_A.log 2>&1
echo "CHAIN_A DONE $(date "+%m-%d_%H:%M")" >> progress.txt
