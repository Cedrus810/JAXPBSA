#!/usr/bin/env bash
# 2026-12-16：full 在 a6_contact fine 处 OOM（2080 Ti）。剩余部分分进程跑（181，用户 2026-12-16："181 跑 别他妈183"）。
set -eo pipefail
cd /home/ruigengji/JAXPBSA/experiments/2026-12-16_table8_grid
P=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=8
$P -u table8_grid.py --systems a6_contact --variants orig,shift_a,shift_b --reuse-dq --out a6c > a6c.log 2>&1 || echo "a6c rc=$?"
$P -u table8_grid.py --systems a6_nocontact --variants orig,shift_a,shift_b --out a6n > a6n.log 2>&1 || echo "a6n rc=$?"
$P -u table8_grid.py --systems a6_contact --variants fine --reuse-dq --out a6c_fine > a6c_fine.log 2>&1 || echo "a6c_fine rc=$?"
$P -u table8_grid.py --systems a6_nocontact --variants fine --reuse-dq --out a6n_fine > a6n_fine.log 2>&1 || echo "a6n_fine rc=$?"
echo done
