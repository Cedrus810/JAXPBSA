#!/bin/bash
# P1：S4 复合物界面方向，3.0 可微 focusing，解析斜率/曲率，8 相位。按相位续跑（s4_focus.py 读已有 json）。
set -uo pipefail
cd /home/ruigengji/JAXPBSA/experiments/2026-12-08_focus_p1
O=${1:-p1}
mkdir -p $O
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
nvidia-smi > $O/nvidia_smi_start.txt
for hf in ${HF_LIST:-0.25 0.1875 0.125}; do
  echo "$(date +%T) start hf$hf" >> $O/progress.log
  $PY s4_focus.py --hf $hf --hc ${HC:-0.5} --phases 8 --out $O/hf$hf.json >> $O/hf$hf.log 2>&1 < /dev/null
  echo "$(date +%T) done hf$hf rc=$?" >> $O/progress.log
done
echo "$(date +%T) all done" >> $O/progress.log
