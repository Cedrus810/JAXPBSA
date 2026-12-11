#!/bin/bash
# 论文第 1、2 组正式作业（fulda RTX 5090）。每项单独进程；各脚本已有输出 JSON 的跳过（可续跑）。
# 计划 docs/superpowers/plans/2026-12-06-jaxpbsa-3-0-paper-experiments-and-release.md §1–§2。
set -uo pipefail
cd /home/ruigengji/JAXPBSA
export PYTHONPATH=/home/ruigengji/JAXPBSA JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
S=experiments/2026-12-06_paper_s4; A=experiments/2026-12-06_paper_a6
O=$S/fulda_5090; OA=$A/fulda_5090; mkdir -p $O $OA
nvidia-smi > $O/nvidia_smi_start.txt
run() { local log=$1; shift; echo "$(date +%T) start $log" >> $O/progress.log
  timeout 3600 "$@" > $log.log 2>&1 < /dev/null; rc=$?
  echo "$(date +%T) done $log rc=$rc" >> $O/progress.log; }
# S4-2 多步长中心差分（fp64，tol 1e-10）
for f in ligand complex; do run $O/fd_$f $PY $S/s4_paper.py fd --frame $f --out $O/fd_$f.json; done
# S4-3 成本：HVP vs 力的中心差分（δ = 1e-3 Å），fp64 与 fp32
for f in ligand complex; do for w in hvp fd; do
  run $O/cost_${f}_${w}_f64 $PY $S/s4_paper.py cost --frame $f --what $w --tol 1e-8 --out $O/cost_${f}_${w}_f64.json
  run $O/cost_${f}_${w}_f32 $PY $S/s4_paper.py cost --frame $f --what $w --dtype float32 --tol 1e-5 --out $O/cost_${f}_${w}_f32.json
done; done
# S4-4 网格 × 相位（fp64，tol 1e-10，8 个相位）
for h in 0.5 0.4 0.3 0.25 0.2; do run $O/grid_ligand_h$h $PY $S/s4_paper.py grid --frame ligand --h $h --out $O/grid_ligand_h$h.json; done
for h in 0.5 0.4 0.35 0.3; do run $O/grid_complex_h$h $PY $S/s4_paper.py grid --frame complex --h $h --out $O/grid_complex_h$h.json; done
# a6-2 18 帧三态能量（fp64）
run $OA/energy_f64 $PY $A/a6_rf.py energy --out $OA/energy_f64.json
# a6-3 代表帧斜率与曲率；a6-4 相位（fp64 与 fp32 各一套：fp64 复合物 HVP 显存未实测）
for d in float64 float32; do t=$([ $d = float64 ] && echo 1e-8 || echo 1e-5); s=${d/float/f}
  run $OA/response_$s $PY $A/a6_rf.py response --dtype $d --tol $t --out $OA/response_$s.json
  for r in rep01 rep02 rep03 rep04 rep05 rep06; do
    run $OA/phases_${r}_$s $PY $A/a6_rf.py phases --replica $r --dtype $d --tol $t --out $OA/phases_${r}_$s.json
  done
done
echo "$(date +%T) all done" >> $O/progress.log
