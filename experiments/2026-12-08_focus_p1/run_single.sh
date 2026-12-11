#!/bin/bash
# 单网格成本基线（审阅意见 2026-12-09 第二轮第 1 项）：make_single_grid_energy，每态一次求解，同一能量定义与同一组平移。
# 每个配置单独进程（峰值显存干净）；已有 json 跳过；OOM 记入 json。
cd /home/ruigengji/JAXPBSA/experiments/2026-12-08_focus_p1
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
O=single
nvidia-smi > $O/nvidia_smi_start.txt
run() { local n=$1; shift; [ -s $O/$n.json ] && return
  echo "$(date +%T) start $n" >> $O/progress.log
  "$@" > $O/$n.log 2>&1 < /dev/null; echo "$(date +%T) done $n rc=$?" >> $O/progress.log; }
for h in 0.5 0.35 0.3 0.25; do run s4_single_h$h $PY s4_focus.py --single --hc $h --phases 8 --out $O/s4_single_h$h.json; done
for h in 0.5 0.35 0.25 0.1875 0.125; do run sphere_single_h$h $PY sphere_ref.py run --mode single --h $h --out $O/sphere_single_h$h.json; done
echo "$(date +%T) all done" >> $O/progress.log
