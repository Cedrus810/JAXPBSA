#!/usr/bin/env bash
# 183（2080 Ti）冒烟：jaxc 编 PBSA CV 导出 → .pjrt；PythonForce 与 molink JaxForce 各跑 2000 步；比较起点偏置力。
# molink 的二进制与运行环境照 /home/ruigengji/molink/experiments/2026-12-07_h2_force_admission/env.sh（kasuga01 编，183 同为 AVX-512）。
# 环境只读使用。可重跑：已有 .pjrt 不重编。
set -eo pipefail
H=/home/ruigengji/JAXPBSA/experiments/2026-12-15_pbcv_speed
ROOT=/home/ruigengji/molink
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
B=$ROOT/projects/openmm-kokkos/build/mb-20261120T163052/cuda
SHIM=$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so
JAXC=$ROOT/experiments/2026-11-25_jaxmlp_base/build/jax_probe/jaxc
MOD=$ROOT/experiments/2026-12-08_jax_overflow/build/libmolink_jax_mlp.so
PJRT=$ENV/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
M=$H/molink_export/pbsa
cd "$H"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
if [[ ! -f $M/model.pjrt ]]; then
  s=$(date +%s)
  "$JAXC" "$PJRT" "$M/model.mlir" "$M/compile_options.pb" "$M/model.pjrt" > "$M/jaxc.log" 2>&1
  echo "jaxc $(( $(date +%s) - s )) s"
  "$ENV/bin/python" -c "import json,sys; p=sys.argv[1]; m=json.load(open(p)); m['arch']='sm_75'; json.dump(m, open(p,'w'), indent=1)" "$M/meta.json"
fi
"$ENV/bin/python" -u run_molink.py python --steps 2000 --out out > run_python.log 2>&1
PYTHONPATH="$B/python:$ROOT" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" LD_PRELOAD="$SHIM" \
  "$ENV/bin/python" -u run_molink.py molink --module "$MOD" --pjrt "$PJRT" --steps 2000 --out out > run_molink.log 2>&1
"$ENV/bin/python" -u run_molink.py compare --out out
