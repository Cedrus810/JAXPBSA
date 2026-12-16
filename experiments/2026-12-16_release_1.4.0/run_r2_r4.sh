#!/usr/bin/env bash
# fulda（用户 2026-12-16 "fulda 直接开炮"）：等 R1 结束后依次跑 R2–R4，全部经 1.4.0 wheel 导入（replay_entry.py）。
set -o pipefail
cd /home/ruigengji/JAXPBSA
H=experiments/2026-12-16_release_1.4.0
W=/home/ruigengji/JAXPBSA/$H/wheel_unpacked
E=experiments/2026-12-07_paper_r1/replay_entry.py
P=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
O=$H/replay_fulda
mkdir -p $O
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1
while ! grep -q "all done" $O/progress.log 2>/dev/null; do sleep 20; done
run() { local name=$1; shift; echo "$(date +%T) start $name" >> $O/progress.log
  timeout 3600 "$@" > $O/$name.log 2>&1 < /dev/null; echo "$(date +%T) done $name rc=$?" >> $O/progress.log; }
T8=experiments/2026-12-16_table8_grid
for s in S4 a6_contact a6_nocontact; do
  run r2_table8_$s bash -c "cd $T8 && $P -u /home/ruigengji/JAXPBSA/$E $W table8_grid.py --systems $s --reuse-dq --out w140_$s"
done
run r2_binding $P -u $E $W $H/scripts/r2_binding.py $O/r2_binding.json
run r3_focus $P -u $E $W $H/scripts/r3_focus.py $O/r3_focus.json
run r4_cln025 $P -u $E $W $H/scripts/r4_cln025.py $O/r4_cln025.json
echo "$(date +%T) r2-r4 all done" >> $O/progress.log
