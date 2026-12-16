#!/usr/bin/env bash
# 第二阶段 2.0 回归（181 CPU，单进程顺序跑）：3.0 全套 → 2.0 回归（M00 同一命令，基线 258 passed）
cd /home/ruigengji/JAXPBSA
P=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=16
$P -m pytest -q -p no:cacheprovider tests/ -k "test_v3" > experiments/2026-12-16_phase2/pytest_v3_final.log 2>&1; echo "v3 rc=$?" >> experiments/2026-12-16_phase2/final_rc.txt
$P -m pytest -p no:cacheprovider -q $(cat experiments/2026-12-04_jaxpbsa3_m00/test_files.txt) > experiments/2026-12-16_phase2/pytest_2_0_final.log 2>&1; echo "2.0 rc=$?" >> experiments/2026-12-16_phase2/final_rc.txt
echo done >> experiments/2026-12-16_phase2/final_rc.txt
