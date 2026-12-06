#!/bin/bash
# 本机 CI（发布前；包版本 1.3.0；docs/JAXPBSA_3_0_USAGE.md §11）：2.0 回归（M00 的 27 个文件）+ 3.0 全套，串行，181 CPU fp64。
# 用法：bash scripts/ci_local.sh [输出目录]（默认 experiments/<今天>_ci）
# GitHub 托管 CI 跑不了全套：测试要用未入库的 data/prepared/、experiments/ 冻结问题与本机 APBS 3.4.1。
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/home/ruigengji/miniforge3/envs/openmm_dev/bin/python}
OUT=${1:-experiments/$(date +%F)_ci}
mkdir -p "$OUT"
export JAX_PLATFORMS=cpu
{
  echo "date: $(date -Iseconds)"
  echo "host: $(hostname)"
  echo "version: $($PY -c 'import jaxpbsa; print(jaxpbsa.__version__)' 2>/dev/null)"
  # 不调 git（git 命令要先问用户；NFS 上 git status 很慢）。版本以 jaxpbsa.__version__ 为准。
  $PY -c 'import sys, numpy, jax, jaxlib, scipy; print("python:", sys.version.split()[0]); print("jax:", jax.__version__, "jaxlib:", jaxlib.__version__); print("numpy:", numpy.__version__); print("scipy:", scipy.__version__)' 2>/dev/null
} > "$OUT/env.txt"

$PY -m pytest -p no:cacheprovider -q --junitxml="$OUT/junit_2_0.xml" \
  $(cat experiments/2026-12-04_jaxpbsa3_m00/test_files.txt) > "$OUT/pytest_2_0.log" 2>&1
rc20=$?
$PY -m pytest -p no:cacheprovider -q --junitxml="$OUT/junit_3_0.xml" tests/test_v3_*.py > "$OUT/pytest_3_0.log" 2>&1
rc30=$?
{
  echo "rc_2_0=$rc20 $(tail -1 "$OUT/pytest_2_0.log")"
  echo "rc_3_0=$rc30 $(tail -1 "$OUT/pytest_3_0.log")"
  echo "finished: $(date -Iseconds)"
} > "$OUT/summary.txt"
cat "$OUT/summary.txt"
exit $(( rc20 != 0 || rc30 != 0 ))
