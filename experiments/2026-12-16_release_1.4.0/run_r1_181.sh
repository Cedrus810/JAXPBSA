#!/bin/bash
# 1.4.0 重放 R1（12-07 R-1 的 6 步）：1.4.0 wheel 解包目录，181（2080 Ti + CPU；fulda 被占，用户 2026-12-16 "你要补跑起来 你就跑"）。各步单独进程，已有输出的跳过。
# 计划 docs/superpowers/plans/2026-12-06-jaxpbsa-3-0-paper-experiments-and-release.md §3（R-1）。
set -uo pipefail
cd /home/ruigengji/JAXPBSA
A=experiments/2026-12-07_paper_r1
W=/home/ruigengji/JAXPBSA/experiments/2026-12-16_release_1.4.0/wheel_unpacked
O=experiments/2026-12-16_release_1.4.0/replay_181
mkdir -p $O
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
S=experiments/2026-12-06_paper_s4
run() { local name=$1; shift; echo "$(date +%T) start $name" >> $O/progress.log
  timeout 1800 "$@" > $O/$name.log 2>&1 < /dev/null; rc=$?
  echo "$(date +%T) done $name rc=$rc" >> $O/progress.log; }
nvidia-smi > $O/nvidia_smi_start.txt
# 1) APBS 3.4.1 对拍：S4 配体，固定离散（CPU）
[ -s $O/apbs/s4lig_fixed/report.json ] || JAX_PLATFORMS=cpu APBS_COMPARE_OUT=$O/apbs run apbs_s4lig_fixed $PY $A/replay_entry.py $W scripts/apbs_compare.py s4lig --mode fixed
# 2) 导数检查：S4 配体多步长中心差分（GPU fp64）
run fd_ligand $PY $A/replay_entry.py $W $S/s4_paper.py fd --frame ligand --out $O/fd_ligand.json
# 3) S4 网格 × 相位：配体 h 0.5 Å，8 个相位
run grid_ligand_h0.5 $PY $A/replay_entry.py $W $S/s4_paper.py grid --frame ligand --h 0.5 --out $O/grid_ligand_h0.5.json
# 4) S4-3：配体 HVP（只比数值，不比计时：设备不同）
run cost_ligand_hvp_f64 $PY $A/replay_entry.py $W $S/s4_paper.py cost --frame ligand --what hvp --tol 1e-8 --out $O/cost_ligand_hvp_f64.json
# 5) a6：rep01 的 3 帧三态能量（fp64）
run a6_energy_rep01 $PY $A/replay_entry.py $W experiments/2026-12-06_paper_a6/a6_rf.py energy --replica rep01 --out $O/a6_energy_rep01.json
# 6) 画图入口：从归档的运行输出重新生成图 1/2/3/5（不用 jaxpbsa）
run figs $PY scripts/build_paper_figs_v06.py --out $O/figs
echo "$(date +%T) all done" >> $O/progress.log
