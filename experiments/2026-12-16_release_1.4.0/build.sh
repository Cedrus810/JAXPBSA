#!/usr/bin/env bash
# 1.4.0 构建（同 1.3.0 做法，experiments/2026-12-06_jaxpbsa3_release/README.md）：源码快照里打 wheel / sdist，不装任何东西
set -eo pipefail
H=/home/ruigengji/JAXPBSA/experiments/2026-12-16_release_1.4.0
P=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
cd "$H"
rm -rf src_snapshot && mkdir -p src_snapshot dist
cp -r /home/ruigengji/JAXPBSA/jaxpbsa /home/ruigengji/JAXPBSA/pyproject.toml /home/ruigengji/JAXPBSA/README.md /home/ruigengji/JAXPBSA/LICENSE src_snapshot/
find src_snapshot/jaxpbsa -name __pycache__ -type d -prune -exec rm -rf {} +
cd src_snapshot
"$P" -m pip wheel . --no-deps --no-build-isolation --no-index -w ../dist > ../build_wheel.log 2>&1
"$P" -c "from setuptools import build_meta as b; print(b.build_sdist('../dist'))" > ../build_sdist.log 2>&1
cd ..
rm -rf wheel_unpacked && mkdir wheel_unpacked && cd wheel_unpacked && "$P" -m zipfile -e ../dist/jaxpbsa-1.4.0-py3-none-any.whl . && cd ..
sha256sum dist/* > dist/SHA256SUMS
ls -l dist
