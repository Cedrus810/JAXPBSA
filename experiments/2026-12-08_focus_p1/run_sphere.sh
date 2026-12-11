#!/bin/bash
# 参考误差 × 成本：平滑球一维参考，均匀网格 vs focusing。每个配置单独进程（峰值显存干净）；已有 json 跳过。
cd /home/ruigengji/JAXPBSA/experiments/2026-12-08_focus_p1
O=sphere
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
nvidia-smi > $O/nvidia_smi_start.txt
run() { local n=$1; shift; [ -s $O/$n.json ] && return
  echo "$(date +%T) start $n" >> $O/progress.log
  $PY sphere_ref.py run "$@" --out $O/$n.json > $O/$n.log 2>&1 < /dev/null
  echo "$(date +%T) done $n rc=$?" >> $O/progress.log; }
for h in 0.5 0.35 0.25 0.1875 0.125; do run uniform_h$h --mode uniform --h $h; done
for hf in 0.25 0.125 0.0625; do run focus_hf$hf --mode focus --h 0.5 --hf $hf; done
echo "$(date +%T) all done" >> $O/progress.log
