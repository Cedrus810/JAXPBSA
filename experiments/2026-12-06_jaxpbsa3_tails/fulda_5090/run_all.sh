#!/bin/bash
# 3.0 GPU 基准重测（fulda RTX 5090，2026-12-06，库仑边界闭式导数之后）。口径同 experiments/2026-12-05_jaxpbsa3_gpu/fulda_5090/run_all.sh。
# 每项单独进程；已有 JSON 的跳过（可续跑）。
set -uo pipefail
cd /home/ruigengji/JAXPBSA
export PYTHONPATH=/home/ruigengji/JAXPBSA JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
O=experiments/2026-12-06_jaxpbsa3_tails/fulda_5090
nvidia-smi > $O/nvidia_smi_start.txt
if [ ! -s $O/diag_total_5090.json ]; then
  echo "$(date +%T) start diag_total" >> $O/progress.log
  timeout 3600 $PY experiments/2026-12-06_jaxpbsa3_tails/diag_total.py $O/diag_total_5090.json > $O/diag_total_5090.log 2>&1 < /dev/null
  rc=$?
  echo "$(date +%T) done diag_total rc=$rc" >> $O/progress.log
fi
for s in small medium large; do
  if [ ! -s $O/${s}_f64.json ]; then
    echo "$(date +%T) start ${s} f64" >> $O/progress.log
    timeout 3600 $PY scripts/benchmark_v3.py --out $O/${s}_f64.json --systems $s --tol 1e-6 --repeats 3 --save-forces > $O/${s}_f64.log 2>&1 < /dev/null
    rc=$?
    echo "$(date +%T) done ${s} f64 rc=$rc" >> $O/progress.log
  fi
  if [ ! -s $O/${s}_f32.json ]; then
    echo "$(date +%T) start ${s} f32" >> $O/progress.log
    timeout 3600 $PY scripts/benchmark_v3.py --out $O/${s}_f32.json --systems $s --tol 1e-5 --repeats 3 --dtype float32 --ref-json $O/${s}_f64.json > $O/${s}_f32.log 2>&1 < /dev/null
    rc=$?
    echo "$(date +%T) done ${s} f32 rc=$rc" >> $O/progress.log
  fi
done
echo "$(date +%T) all done" >> $O/progress.log
