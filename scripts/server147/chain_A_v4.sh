#!/bin/bash
: "${WARPMC_DEV:?set WARPMC_DEV: work root that holds the VTM trees and run directories}"
# yvvyee: 12-14 사용자 결정(EncT 는 원 실행 시간 사용)으로 chain_A_v3.sh 대체. 모델 A1·A2 실행기는 v3 이 띄운 것을 그대로 두고,
#   그 종료 표지를 기다려 post2 를 SKIP_ENCT=1(교차 복호 검사와 DecT 만)로 실행한다.
# 사용: setsid nohup ./chain_A_v4.sh > chain_A_v4.log 2>&1 < /dev/null &
set -u
ROOT=$WARPMC_DEV/c2s; cd $ROOT
w() { until grep -q "$1" progress.txt; do sleep 600; done; }
w "^C2S modelgpuproxy \[A1 A2 G\] DONE"
echo "CHAIN_A post2 A1 A2 start $(date "+%m-%d_%H:%M")" >> progress.txt
MODE=model_proxy SKIP_ENCT=1 ./c2s_post2.sh "A1 A2" 30 > post2_model_proxy_A.log 2>&1
echo "CHAIN_A DONE $(date "+%m-%d_%H:%M")" >> progress.txt
