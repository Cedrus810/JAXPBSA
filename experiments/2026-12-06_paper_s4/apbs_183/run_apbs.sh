#!/bin/bash
# 论文 S4-1：S4 复合物对 APBS 3.4.1（183 CPU；APBS 只在 180/183 可见）。输出在本目录（APBS_COMPARE_OUT）。
set -uo pipefail
cd /home/ruigengji/JAXPBSA
export PYTHONPATH=/home/ruigengji/JAXPBSA JAX_PLATFORMS=cpu APBS_COMPARE_OUT=experiments/2026-12-06_paper_s4/apbs_183
export OMP_NUM_THREADS=40 MKL_NUM_THREADS=40
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
O=experiments/2026-12-06_paper_s4/apbs_183
run() { local name=$1; shift; echo "$(date +%T) start $name" >> $O/progress.log
  timeout 7200 "$@" > $O/$name.log 2>&1 < /dev/null; rc=$?
  echo "$(date +%T) done $name rc=$rc" >> $O/progress.log; }
# 1) 固定离散（JAX 读 APBS 的电荷/介电图）：spl0、srfm mol、bcfl zero、无盐（同 Table 1 第一行）
[ -s $O/s4complex_fixed/report.json ] || run fixed $PY scripts/apbs_compare.py s4complex --mode fixed
# 2) 3.0 同款模型：spl4 电荷 + spl4 表面（JAX 自建面介电并与 APBS 逐面比）、sdh、0.15 M
[ -s $O/s4complex_apbsspl4_salt0.15_sdh_spl4/report.json ] || run spl4_sdh_salt $PY scripts/apbs_compare.py s4complex --mode apbsspl4 --chgm spl4 --bcfl sdh --salt 0.15
echo "$(date +%T) all done" >> $O/progress.log
