#!/usr/bin/env bash
# 与原包 scripts/add_h_reduce.sh 相同的 reduce 参数（v2.1 设计稿 §2.3），只把目录指向本包、起点改为 v2mb1/v2mb2。183 上运行。
set -euo pipefail
REDUCE="${REDUCE:-/home/ruigengji/miniforge3/envs/openmm_dev/bin/reduce}"
P=/home/ruigengji/JAXPBSA/experiments/2026-11-14_ppi_bioemu2_starts
for d in "$P"/inputs/modeller_v21/*/; do
  for m in ${STARTS:-v2mb1 v2mb2}; do
    h="$d/heavy_$m.pdb"
    [ -f "$h" ] || continue
    rc=0; "$REDUCE" -NOFLIP -HIS -NUClear -Nterm25 "$h" > "$d/reduced_$m.pdb" 2> "$d/reduced_$m.log" || rc=$?
    if [ "$rc" -gt 1 ]; then echo "reduce failed ($rc) on $h" >&2; exit 1; fi
    his=$(awk 'substr($0,1,4)=="ATOM" && substr($0,18,3)=="HIS" && substr($0,22,1)=="A" { n=substr($0,13,4); gsub(/ /,"",n); r=substr($0,23,4)+0; if (n=="HD1"||n=="HE2") printf "%s%d ", n, r }' "$d/reduced_$m.pdb")
    echo "$(basename "$d")/$m: $(grep -c '^ATOM' "$d/reduced_$m.pdb") atoms; His H: $his"
  done
done
