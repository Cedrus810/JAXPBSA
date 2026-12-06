#!/bin/bash
# 2.0 收尾 A.2: fulda RTX 5090 上的 GPU 证据 (T1 S4 前后对照, T2 profiling, T3 预条件器)。顺序单进程。
set -uo pipefail
cd /home/ruigengji/JAXPBSA
D=experiments/2026-12-04_jaxpbsa2_gpu_5090
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=24 MKL_NUM_THREADS=24
BEFORE=experiments/2026-12-01_jaxpbsa2_phase1/jaxpbsa_before
step() { echo "[$(date '+%F %T')] START $1" >> $D/progress.log; shift; "$@"; echo "[$(date '+%F %T')] END rc=$?" >> $D/progress.log; }
nvidia-smi > $D/nvidia_smi_start.txt
step T1_before_1 $PY $D/s4_variant.py $BEFORE $D/s4_before_1.json          > $D/t1_before_1.log 2>&1
step T1_before_2 $PY $D/s4_variant.py $BEFORE $D/s4_before_2.json          > $D/t1_before_2.log 2>&1
step T1_sweeps_1 $PY $D/s4_variant.py . $D/s4_after_sweeps_1.json sweeps   > $D/t1_sweeps_1.log 2>&1
step T1_sweeps_2 $PY $D/s4_variant.py . $D/s4_after_sweeps_2.json sweeps   > $D/t1_sweeps_2.log 2>&1
step T1_dense    $PY $D/s4_variant.py . $D/s4_after_dense.json             > $D/t1_dense.log 2>&1
step T2_profile  $PY scripts/profile_pb2.py $D/profile                     > $D/t2_profile.log 2>&1
step T3_bench    $PY scripts/benchmark_preconditioners.py --out $D/precond > $D/t3_bench.log 2>&1
for m in jacobi mg chebyshev dst; do
  step T3_peak_$m $PY scripts/benchmark_preconditioners.py --out $D/precond_peak_$m --methods $m --filter s4_complex --reps 3 > $D/t3_peak_$m.log 2>&1
done
echo "[$(date '+%F %T')] ALL DONE" >> $D/progress.log
