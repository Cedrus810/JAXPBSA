#!/bin/bash
# 重跑 a6 三组（2026-12-09 第一轮的原始 JSON 被 summarize_a6.py 的路径 bug 覆盖，见 README）。同参数、同脚本。
cd /home/ruigengji/JAXPBSA/experiments/2026-12-08_focus_p1
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
run() { local n=$1; shift; echo "$(date +%T) start $n (rerun)" >> item3/progress.log
  "$@" >> item3/$n.log 2>&1 < /dev/null; echo "$(date +%T) done $n rc=$? (rerun)" >> item3/progress.log; }
run a6_others $PY a6_focus.py --frames others --out item3/a6_others.json
run a6_margin3 $PY a6_focus.py --margin 3 --out item3/a6_margin3.json
run a6_margin7 $PY a6_focus.py --margin 7 --out item3/a6_margin7.json
echo "$(date +%T) rerun all done" >> item3/progress.log
