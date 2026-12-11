#!/bin/bash
# S4 均匀网格配对基线：与 focusing 同一组平移（rng(1)，[0,0.625)³）、同一离散能量（½ρᵀΔu，spl4）、同一导数算法（jvp of jvp）。
cd /home/ruigengji/JAXPBSA/experiments/2026-12-08_focus_p1
O=p1_fulda
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
for h in 0.5 0.35; do
  echo "$(date +%T) start uniform_h$h" >> $O/progress.log
  $PY s4_focus.py --uniform --hc $h --phases 8 --out $O/uniform_h$h.json >> $O/uniform_h$h.log 2>&1 < /dev/null
  echo "$(date +%T) done uniform_h$h rc=$?" >> $O/progress.log
done
