#!/usr/bin/env bash
# 181 串行：R5（molink，先跑——用户等的是这项）→ R1 → R2–R4。各自出错不拦后续。
cd /home/ruigengji/JAXPBSA/experiments/2026-12-16_release_1.4.0
bash run_r5_181.sh; bash run_r1_181.sh; bash run_r2_r4_181.sh
echo "$(date +%T) ALL done" >> replay_181/progress.log
