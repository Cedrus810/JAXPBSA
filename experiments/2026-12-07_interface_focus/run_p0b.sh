#!/bin/bash
# P0b：曲率剩余波动是不是差分噪声底。h_f 0.125 Å，第 1 个相位（与 P0 同一平移），δ × tol 扫描；已有 json 的跳过。
# 判读：同一相位的曲率若随 δ 按 1/δ² 变化、或随 tol 收紧而变，就是求解误差经差分放大；若稳定，就是网格/分区本身。
set -uo pipefail
cd /home/ruigengji/JAXPBSA/experiments/2026-12-07_interface_focus
O=${1:-p0b}
mkdir -p $O
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
nvidia-smi > $O/nvidia_smi_start.txt
for tol in 1e-11 1e-13; do for dl in 0.01 0.02 0.04 0.08; do
  n=hf0.125_p1_d${dl}_tol${tol}
  echo "$(date +%T) start $n" >> $O/progress.log
  $PY probe_focus.py run --mode auto --hf 0.125 --phases 1 --delta $dl --tol $tol --out $O/$n.json > $O/$n.log 2>&1 < /dev/null
  echo "$(date +%T) done $n rc=$?" >> $O/progress.log
done; done
echo "$(date +%T) all done" >> $O/progress.log
