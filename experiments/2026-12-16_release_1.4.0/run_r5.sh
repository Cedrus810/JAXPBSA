#!/usr/bin/env bash
# R5 fulda（用户 2026-12-16 "fulda 直接开炮"）：等 R2–R4 结束后跑。molink 二进制照 molink 项目在 fulda 上验证过的组合
# （experiments/2026-12-07_h2_force_admission/fulda/run_fulda.sh：conda 编译器编的 jaxc、jax_mlp-20261216 模块、async-20261124 插件、
# openmm_dev_cueq 的 PJRT 插件、180 的 openmm_dev 副本跑 OpenMM），环境只读。
set -o pipefail
cd /home/ruigengji/JAXPBSA
H=/home/ruigengji/JAXPBSA/experiments/2026-12-16_release_1.4.0
W=$H/wheel_unpacked
O=$H/replay_fulda/r5_molink
mkdir -p $O
ROOT=/home/ruigengji/molink
P=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
ENVM=/home/canna/miniforge3/envs/openmm_dev
B=$ROOT/projects/openmm-kokkos/build/async-20261124T204854/cuda
SHIM=$ROOT/experiments/2026-11-25_jaxmlp_base/build/shim/libprimary_ctx_shim.so
JAXC=$H/molink_build_fulda/jaxc                     # 2026-12-16 fulda 本机 conda g++ 编（用户 "你别181 编译了"）
MOD=$H/molink_build_fulda/libmolink_jax_mlp.so
PJRT=/home/ruigengji/miniforge3/envs/openmm_dev_cueq/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8
PG=$H/replay_fulda/progress.log
st() { echo "$(date +%T) $*" >> $PG; }
st "start r5 config"; PYTHONPATH=$W $P -u $H/scripts/r5_molink.py config --out $O > $O/config.log 2>&1; st "r5 config rc=$?"
st "start r5 export"; PYTHONPATH=$W:$ROOT JAX_PLATFORMS=cpu $P -m molink.jaxmlp.export --model jaxpbsa.md.molink_adapter:load \
  --model-config $O/config/config.json --symbols "$(cat experiments/2026-12-15_pbcv_speed/molink_export/symbols.txt)" --periodic \
  --out $O/pbsa > $O/export.log 2>&1; st "r5 export rc=$?"
st "start r5 jaxc"; "$JAXC" "$PJRT" $O/pbsa/model.mlir $O/pbsa/compile_options.pb $O/pbsa/model.pjrt > $O/jaxc.log 2>&1; st "r5 jaxc rc=$?"
$P -c "import json,sys; p=sys.argv[1]; m=json.load(open(p)); m['arch']='sm_120'; json.dump(m, open(p,'w'), indent=1)" $O/pbsa/meta.json
st "start r5 python"; PYTHONPATH=$W timeout 3600 $P -u $H/scripts/r5_molink.py python --out $O --steps 2000 > $O/python.log 2>&1; st "r5 python rc=$?"
st "start r5 molink"; PYTHONPATH="$B/python:$ROOT" OPENMM_KOKKOS_PLUGIN_DIR="$B/plugins" OPENMM_PLUGIN_DIR="$ENVM/lib/plugins" LD_PRELOAD="$SHIM" \
  timeout 3600 $ENVM/bin/python -u $H/scripts/r5_molink.py molink --out $O --steps 2000 --model $O/pbsa --module $MOD --pjrt $PJRT \
  > $O/molink.log 2>&1; st "r5 molink rc=$?"
$P $H/scripts/r5_molink.py compare --out $O > $O/compare.log 2>&1; st "r5 compare rc=$?"
st "r5 all done"
