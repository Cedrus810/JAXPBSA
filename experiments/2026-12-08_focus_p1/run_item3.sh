#!/bin/bash
# 对面意见第 3 项：a6 其余 12 帧（选帧稳健性）；细盒大小敏感性（a6 代表帧与 S4，margin 3 / 7 Å，现行 5 Å）。
# a6_focus.py 按 (帧, 相位) 续跑；s4_focus.py 按相位续跑。
cd /home/ruigengji/JAXPBSA/experiments/2026-12-08_focus_p1
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
mkdir -p item3
run() { local n=$1; shift; echo "$(date +%T) start $n" >> item3/progress.log
  "$@" >> item3/$n.log 2>&1 < /dev/null; echo "$(date +%T) done $n rc=$?" >> item3/progress.log; }
run a6_others $PY a6_focus.py --frames others --out item3/a6_others.json
run a6_margin3 $PY a6_focus.py --margin 3 --out item3/a6_margin3.json
run a6_margin7 $PY a6_focus.py --margin 7 --out item3/a6_margin7.json
run s4_margin3 $PY s4_focus.py --hf 0.125 --hc 0.5 --margin 3 --phases 8 --out item3/s4_margin3.json
run s4_margin7 $PY s4_focus.py --hf 0.125 --hc 0.5 --margin 7 --phases 8 --out item3/s4_margin7.json
echo "$(date +%T) all done" >> item3/progress.log
