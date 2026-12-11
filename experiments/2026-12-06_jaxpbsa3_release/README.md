# 2026-12-06 JAXPBSA 发布工程（包版本 1.3.0）

用户原话（2026-12-06）："发布工程 你需要管"；随后"好的 这些玩意儿版本号 你写成1.3.0 不写3.0.0"。计划 `docs/superpowers/plans/2026-12-06-jaxpbsa-3-0-paper-experiments-and-release.md` §4。

## 改动

- `pyproject.toml`：
  - version 0.1.0 → **1.3.0**（先写成 3.0.0，用户改为 1.3.0）；
  - description 改为可微 PB 静电学库；
  - `dependencies` 加 `scipy`。scipy 是运行时依赖：`apbs/derived.py`、`surface_mol.py`、`apolar.py` 在导入时就用到 `scipy.spatial.cKDTree`，`diagnostics/radial.py` 用 `scipy.integrate`。原来漏写了。
- `jaxpbsa/__init__.py`：`__version__` 改为 1.3.0。
- `docs/JAXPBSA_3_0_USAGE.md`：
  - §9 依赖支持矩阵（只列实测过的组合）；
  - §10 从 2.0 迁移；
  - §11 测试与本机 CI。
- `scripts/ci_local.sh`（新）：本机 CI。依次跑 2.0 回归（M00 的 27 个文件）和 3.0 全套，串行，输出 JUnit XML 和摘要。不调用 git。
  - 不用 GitHub 托管 CI 的原因：测试要用未入库的 `data/prepared/`、`experiments/` 下的冻结问题集，以及本机的 APBS 3.4.1。
- `CHANGELOG.md`：1.3.0 发布说明。

## 构建（在源码快照里，不在仓库根目录留构建产物）

- `src_snapshot/`：`jaxpbsa/`（去掉 `__pycache__`）、`pyproject.toml`、`README.md`、`LICENSE` 的拷贝。
- wheel：`pip wheel . --no-deps --no-build-isolation --no-index`，用的是 openmm_dev 里已有的 setuptools 81.0.0，没有安装任何东西。产物 `dist/jaxpbsa-1.3.0-py3-none-any.whl`，243,207 字节，sha256 `59a32ca79dc289a1eaf690bf3c409b32336346e1b8daf827c5c65a15a3b00d56`。日志 `build_wheel.log`。
- sdist：环境里的 `build` 包不是 PyPA 的打包工具（`python -m build` 报 "No module named build.__main__"），所以改用 `setuptools.build_meta.build_sdist`。产物 `dist/jaxpbsa-1.3.0.tar.gz`，205,821 字节。日志 `build_sdist.log`。
- 先按 3.0.0 打过一次，wheel 243,205 字节、sha256 `6d6805fd…c79c50`；用户改版本号后，这批产物连同它的解包目录都移到了 `dist/superseded_3.0.0/`，没有删除。1.3.0 的快照除了版本号以外与仓库源码逐文件相同（`diff -rq`）。
- 1.3.0 的元数据：`Version: 1.3.0`，`Requires-Dist` 为 numpy、jax、scipy，另有可选依赖 openmm、mdtraj、pytest。
- 内容核对：wheel 和 sdist 都含 92 个 `.py` 文件，与源码数目相同；16 个子包齐全；`pb/_tables/gauss_selfcorr_ein1_eout78.5.npz` 也在。
- 隔离导入：1.3.0 的 wheel 解包到 `wheel_unpacked/`（`smoke/wheel_smoke_1.3.0.log`，结果与 3.0.0 那版逐位相同；3.0.0 那版的日志 `smoke/wheel_smoke.log`）。wheel 解包到 `wheel_unpacked/`，用 `python -I smoke/wheel_smoke.py wheel_unpacked` 跑 USAGE §1 的最小例子，`jaxpbsa.__file__` 确认指向解包目录，不是仓库源码。结果见 `smoke/wheel_smoke.log`：
  - 版本 1.3.0；
  - 能量 −195.955 kJ/mol，状态 [0, 0]，grad_valid = True；
  - 力 ±258–261 kJ/mol/nm；
  - HVP 正常返回。

## 本机 CI（`experiments/2026-12-06_ci/`）

- 第一次启动时，脚本里有 `git status`，在 NFS 上卡了约 1.5 分钟；我在它运行中改了脚本，bash 是边执行边读脚本的，进程因此中断。这是我的操作失误，没有产生测试结果。
- 去掉 git 调用后重新运行，PID 3658594，记在 `pids.txt`。16:34–17:34，`summary.txt`：
  - 2.0 回归 **258 passed**（855 s）；
  - 3.0 全套 **106 passed, 1 skipped**（2520 s；跳过的是慢测试 `test_qeq_pb_implicit_derivatives`）。
  - JUnit XML 在 `junit_2_0.xml`、`junit_3_0.xml`。
- 这一轮是在版本号改成 1.3.0 之前启动的，所以 `env.txt` 里记的是 3.0.0。两次之间只改了版本字符串，没有动代码。

## 还要用户做的

- 打 tag `v1.3.0`、推送：属于 git 操作。

## 2026-12-07 更正

这里的 1.3.0 wheel/sdist 早于当天的 fp32 spl4 NaN 修复，已挪到 `dist/superseded_1.3.0_pre_nanfix/`。以 `../2026-12-07_paper_r1/release/` 里用最终源码重打的那份为准（sha256 `b276c86e…5caa47`）。
- 是否发布到 PyPI 或公开存档：由作者定。
