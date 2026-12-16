#!/usr/bin/env bash
# R5 181（2080 Ti）：12-15 同一套 molink 二进制（kasuga01 编，本机原生），环境只读。用户 2026-12-16 "你要补跑起来 你就跑"。
set -o pipefail
cd /home/ruigengji/JAXPBSA
H=/home/ruigengji/JAXPBSA/experiments/2026-12-16_release_1.4.0
W=$H/wheel_unpacked
O=$H/replay_181/r5_molink
mkdir -p $O
ROOT=/home/ruigengji/molink
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
P=$ENV/bin/python
B=$ROOT/projects/openmm-kokkos/build/mb-20261120T163052/cuda
SHIM=$ROOT/projects/openmm-kokkos/build-k01/cuda-plugin/libprimary_ctx_shim.so
JAXC=$ROOT/experiments/2026-11-25_jaxmlp_base/build/jax_probe/jaxc
MOD=$ROOT/experiments/2026-12-08_jax_overflow/build/libmolink_jax_mlp.so
PJRT=$ENV/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8
PG=$H/replay_181/progress.log
st() { echo "$(date +%T) $*" >> $PG; }
st "start r5 config"; PYTHONPATH=$W JAX_PLATFORMS=cpu $P -u $H/scripts/r5_molink.py config --out $O > $O/config.log 2>&1; st "r5 config rc=$?"
st "start r5 export"; PYTHONPATH=$W:$ROOT JAX_PLATFORMS=cpu $P -m molink.jaxmlp.export --model jaxpbsa.md.molink_adapter:load \
  --model-config $O/config/config.json --symbols "$(cat experiments/2026-12-15_pbcv_speed/molink_export/symbols.txt)" --periodic \
  --out $O/pbsa > $O/export.log 2>&1; st "r5 export rc=$?"
st "start r5 jaxc"; "$JAXC" "$PJRT" $O/pbsa/model.mlir $O/pbsa/compile_options.pb $O/pbsa/model.pjrt > $O/jaxc.log 2>&1; st "r5 jaxc rc=$?"
$P -c "import json,sys; p=sys.argv[1]; m=json.load(open(p)); m['arch']='sm_75'; json.dump(m, open(p,'w'), indent=1)" $O/pbsa/meta.json
st "start r5 python"; PYTHONPATH=$W timeout 3600 $P -u $H/scripts/r5_molink.py python --out $O --steps 2000 > $O/python.log 2>&1; st "r5 python rc=$?"
st "start r5 molink"; PYTHONPATH="$B/python:$ROOT" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENV/lib/plugins" LD_PRELOAD="$SHIM" \
  timeout 3600 $P -u $H/scripts/r5_molink.py molink --out $O --steps 2000 --model $O/pbsa --module $MOD --pjrt $PJRT \
  > $O/molink.log 2>&1; st "r5 molink rc=$?"
$P $H/scripts/r5_molink.py compare --out $O > $O/compare.log 2>&1; st "r5 compare rc=$?"
st "r5 all done"
