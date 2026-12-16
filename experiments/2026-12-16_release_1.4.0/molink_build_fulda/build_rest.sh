#!/usr/bin/env bash
# fulda 本机：等 jax_probe/build.sh（jaxc）结束，再编 jax_mlp 模块（conda 编译器；用户 2026-12-16 "你别181 编译了"）。molink 源码只读。
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
OUT=/home/ruigengji/JAXPBSA/experiments/2026-12-16_release_1.4.0/molink_build_fulda
cd $OUT
while kill -0 1408580 2>/dev/null; do sleep 10; done
[ -x $OUT/jaxc ] || { echo "$(date -Is) jaxc 未生成，重编" >> status.txt; CXX=$ENV/bin/x86_64-conda-linux-gnu-c++ bash /home/ruigengji/molink/sdk/examples/jax_probe/build.sh $OUT >> build_jaxc.log 2>&1; }
echo "$(date -Is) jaxc rc: $([ -x $OUT/jaxc ] && echo ok || echo missing)" >> status.txt
CXX=$ENV/bin/x86_64-conda-linux-gnu-c++ bash /home/ruigengji/molink/sdk/modules/jax_mlp/build.sh $OUT > build_jax_mlp.log 2>&1
echo "$(date -Is) jax_mlp rc=$?" >> status.txt
echo "$(date -Is) done" >> status.txt
