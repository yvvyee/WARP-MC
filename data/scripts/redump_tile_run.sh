#!/bin/bash
: "${WARPMC_DEV:?set WARPMC_DEV: work root that holds the VTM trees and run directories}"
# yvvyee: 타일 재덤프 748건 (CTC A·B 전체 길이 먼저), 16 병렬
cd $WARPMC_DEV/oracle_runs; mkdir -p bvi_orig/dump_tile ctc23/dump_tile
sed "s|/dump_int/|/dump_tile/|" redump_jobs.txt > redump_tile_jobs.txt
{ grep -E "ctc23/dump_tile/(A|B)_" redump_tile_jobs.txt; grep -vE "ctc23/dump_tile/(A|B)_" redump_tile_jobs.txt; } > redump_tile_order.txt
echo "REDUMP_TILE START $(date "+%m-%d_%H:%M") jobs $(wc -l < redump_tile_order.txt)" >> redump_tile_progress.txt
xargs -P 16 -n 6 ./redump_tile.sh < redump_tile_order.txt >> redump_tile_progress.txt 2>&1
echo "REDUMP_TILE DONE $(date "+%m-%d_%H:%M")" >> redump_tile_progress.txt
