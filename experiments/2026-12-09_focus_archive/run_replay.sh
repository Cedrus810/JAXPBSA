#!/bin/bash
# 只读归档输入的重放（PYTHONPATH 不含项目，jaxpbsa 从 archive/src 导入；replay_focus.py 断言导入路径在归档内）。
cd /home/ruigengji/JAXPBSA/experiments/2026-12-09_focus_archive
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
A=archive
O=experiments/2026-12-08_focus_p1
run() { local n=$1; shift; echo "$(date +%T) start $n" >> replay/progress.log
  (cd /tmp && $PY -I /home/ruigengji/JAXPBSA/experiments/2026-12-09_focus_archive/replay_focus.py "$@") > replay/$n.log 2>&1 < /dev/null
  echo "$(date +%T) done $n rc=$?" >> replay/progress.log; }
nvidia-smi > replay/nvidia_smi_start.txt
run s4_hf0.125 s4 --archive $PWD/$A --hf 0.125 --phases 2 --ref outputs/$O/p1_fulda/hf0.125.json --out $PWD/replay/s4_hf0.125.json
run s4_hf0.25 s4 --archive $PWD/$A --hf 0.25 --phases 2 --ref outputs/$O/p1_yayoi30/hf0.25.json --out $PWD/replay/s4_hf0.25.json
run a6_rep01 a6 --archive $PWD/$A --replica rep01 --phases 1 --ref outputs/$O/a6_fulda/a6_focus.json --out $PWD/replay/a6_rep01.json
echo "$(date +%T) all done" >> replay/progress.log
