#!/bin/bash
# 183 2080 Ti 冒烟：每个新脚本最小规模一次，串行。
set -uo pipefail
cd /home/ruigengji/JAXPBSA
export PYTHONPATH=/home/ruigengji/JAXPBSA XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
S=experiments/2026-12-06_paper_s4
A=experiments/2026-12-06_paper_a6
run() { local name=$1; shift; echo "$(date +%T) start $name" >> $S/smoke_183/progress.log
  timeout 1200 "$@" > $S/smoke_183/$name.log 2>&1; rc=$?
  echo "$(date +%T) done $name rc=$rc" >> $S/smoke_183/progress.log; }
run fd_ligand $PY $S/s4_paper.py fd --frame ligand --out $S/smoke_183/fd_ligand.json
run grid_ligand $PY $S/s4_paper.py grid --frame ligand --h 0.5 --phases 2 --out $S/smoke_183/grid_ligand.json
run cost_ligand_hvp $PY $S/s4_paper.py cost --frame ligand --what hvp --out $S/smoke_183/cost_ligand_hvp.json
run cost_complex_fd_f32 $PY $S/s4_paper.py cost --frame complex --what fd --dtype float32 --tol 1e-5 --out $S/smoke_183/cost_complex_fd_f32.json
run a6_energy $PY $A/a6_rf.py energy --limit 1 --dtype float32 --tol 1e-5 --out $A/smoke_183/energy.json
run a6_response $PY $A/a6_rf.py response --limit 1 --dtype float32 --tol 1e-5 --out $A/smoke_183/response.json
echo "$(date +%T) all done" >> $S/smoke_183/progress.log
