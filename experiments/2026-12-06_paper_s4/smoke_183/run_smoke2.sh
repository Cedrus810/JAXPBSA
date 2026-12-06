#!/bin/bash
# 183 冒烟补充：a6 response/phases 在 h = 0.8 Å 粗网格上走通代码路径（0.5 Å 在 2080 Ti 11 GB 上 HVP OOM）。
set -uo pipefail
cd /home/ruigengji/JAXPBSA
export PYTHONPATH=/home/ruigengji/JAXPBSA XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
S=experiments/2026-12-06_paper_s4
A=experiments/2026-12-06_paper_a6
run() { local name=$1; shift; echo "$(date +%T) start $name" >> $S/smoke_183/progress2.log
  timeout 1200 "$@" > $S/smoke_183/$name.log 2>&1; rc=$?
  echo "$(date +%T) done $name rc=$rc" >> $S/smoke_183/progress2.log; }
run a6_response_h08 $PY $A/a6_rf.py response --limit 1 --h 0.8 --dtype float32 --tol 1e-5 --out $A/smoke_183/response_h08.json
run a6_phases_h08 $PY $A/a6_rf.py phases --replica rep01 --phases 2 --h 0.8 --dtype float32 --tol 1e-5 --out $A/smoke_183/phases_h08.json
echo "$(date +%T) all done" >> $S/smoke_183/progress2.log
