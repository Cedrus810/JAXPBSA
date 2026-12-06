#!/bin/bash
# 3.0 GPU 基准（fulda RTX 5090）。每个 (体系, 精度) 单独进程（峰值显存干净）；已有 JSON 的跳过（可续跑）。
set -uo pipefail
cd /home/ruigengji/JAXPBSA
export PYTHONPATH=/home/ruigengji/JAXPBSA JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
O=experiments/2026-12-05_jaxpbsa3_gpu/fulda_5090
nvidia-smi > $O/nvidia_smi_start.txt
for s in small medium large; do
  if [ ! -s $O/${s}_f64.json ]; then
    echo "$(date +%T) start ${s} f64" >> $O/progress.log
    timeout 3600 $PY scripts/benchmark_v3.py --out $O/${s}_f64.json --systems $s --tol 1e-6 --repeats 3 --save-forces > $O/${s}_f64.log 2>&1 < /dev/null
    rc=$?  # 必须紧跟命令：$(date) 会把 $? 重置为 0（attempt1 的 rc=0 就是这么来的）
    echo "$(date +%T) done ${s} f64 rc=$rc" >> $O/progress.log
  fi
  if [ ! -s $O/${s}_f32.json ]; then
    echo "$(date +%T) start ${s} f32" >> $O/progress.log
    timeout 3600 $PY scripts/benchmark_v3.py --out $O/${s}_f32.json --systems $s --tol 1e-5 --repeats 3 --dtype float32 --ref-json $O/${s}_f64.json > $O/${s}_f32.log 2>&1 < /dev/null
    rc=$?
    echo "$(date +%T) done ${s} f32 rc=$rc" >> $O/progress.log
  fi
done
# 批量显存与吞吐（fp32）
for spec in "medium 1" "medium 2" "medium 4" "medium 8" "large 1" "large 2" "large 4"; do
  set -- $spec
  if [ ! -s $O/batch_${1}_b${2}.json ]; then
    echo "$(date +%T) start batch ${1} b${2}" >> $O/progress.log
    timeout 3600 $PY scripts/benchmark_v3_batch.py --system $1 --batch $2 --dtype float32 --out $O/batch_${1}_b${2}.json > $O/batch_${1}_b${2}.log 2>&1 < /dev/null
    rc=$?
    echo "$(date +%T) done batch ${1} b${2} rc=$rc" >> $O/progress.log
  fi
done
echo "$(date +%T) all done" >> $O/progress.log
