#!/bin/bash
# P0：focusing 能否压住 S4 复合物界面的网格伪曲率。计划 docs/superpowers/plans/2026-12-07-interface-curvature-focus.md。
# 按配置串行，已有 json 的跳过（按配置续跑）。
set -uo pipefail
cd /home/ruigengji/JAXPBSA/experiments/2026-12-07_interface_focus
O=${1:-p0_183}
mkdir -p $O
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
run() { local name=$1; shift; echo "$(date +%T) start $name" >> $O/progress.log
  "$@" --out $O/$name.json > $O/$name.log 2>&1 < /dev/null; rc=$?
  echo "$(date +%T) done $name rc=$rc" >> $O/progress.log; }
nvidia-smi > $O/nvidia_smi_start.txt
run manual_h0.5   $PY probe_focus.py run --mode manual --h 0.5 --phases 8
run auto_hf0.25   $PY probe_focus.py run --mode auto --hf 0.25 --phases 8
run auto_hf0.1875 $PY probe_focus.py run --mode auto --hf 0.1875 --phases 8
run auto_hf0.125  $PY probe_focus.py run --mode auto --hf 0.125 --phases 8
echo "$(date +%T) all done" >> $O/progress.log
