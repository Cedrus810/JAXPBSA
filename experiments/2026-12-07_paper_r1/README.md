# 2026-12-07 R-1：发行快照上的短流程回放与归档

用户原话（2026-12-07）："R1 可以做"。对应审阅稿 v0.6 的 `[PENDING R-1]`。计划：`docs/superpowers/plans/2026-12-06-jaxpbsa-3-0-paper-experiments-and-release.md` §3。

## 1. 发行快照（`release/`）

- 2026-12-06 16:48 打的那份 1.3.0 wheel，比当天 fp32 spl4 NaN 修复（`functional/surface.py`）早。核对快照和仓库，只有这一个文件不同。
- 所以用当前源码重新打 1.3.0：
  - 快照 `release/src_snapshot/` 与仓库 `jaxpbsa/` 逐文件相同（`diff -rq`）；
  - wheel `release/dist/jaxpbsa-1.3.0-py3-none-any.whl`，243,479 字节，sha256 `b276c86eabc2c6a777e035d66199d2310096222bf4cdedd0830c76782d5caa47`；
  - sdist `jaxpbsa-1.3.0.tar.gz`，206,070 字节；
  - wheel 里有 92 个 `.py` 文件和 1 个 npz，其中 `surface.py` 与仓库逐字节相同。
- 旧的那份 1.3.0 没有删，挪到 `../2026-12-06_jaxpbsa3_release/dist/superseded_1.3.0_pre_nanfix/`。版本号都是 1.3.0：以本目录这份为准，tag `v1.3.0` 应当指向包含 NaN 修复的提交。

## 2. 回放（`replay_183/`，183：2080 Ti + CPU，14:58–15:27）

- 入口 `replay_entry.py`：先从 `release/wheel_unpacked/` 导入 jaxpbsa，再运行原脚本。每一步的日志都记录了实际加载路径：5 个计算步骤加载 45–48 个 jaxpbsa 模块，**全部来自 wheel**（"outside wheel: []"）。
- 脚本 `run_replay.sh`，各步 rc = 0（`replay_183/progress.log`）。开跑前 183 的 GPU 空闲（`nvidia_smi_start.txt`）。
- 比对脚本 `compare_replay.py` → `compare_replay.json`，对照的是正式结果（fulda 5090、2026-12-01 APBS 对拍、`docs/paper_assets`）：

| 步骤 | 内容 | 与正式结果比 |
|---|---|---|
| 1 | APBS 3.4.1 对拍：S4 配体，固定离散（CPU） | 电势差、残差、能量差、APBS 能量（14,915.892 kT）**完全相同** |
| 2 | 多步长中心差分：S4 配体（fp64，tol 1e-10） | 斜率、曲率相对差 1.0e-15，能量相同；差分误差的最小值同一量级（斜率 6.8e-8 对 8.3e-8，曲率 8.7e-10 对 1.3e-8，两者的舍入下限不同） |
| 3 | 网格 × 相位：S4 配体，h 0.5 Å，8 个相位 | 平移量完全相同；每个相位的能量、斜率、曲率相对差 ≤ 3.9e-15 |
| 4 | HVP：S4 配体（fp64，tol 1e-8） | 曲率相对差 4.1e-16。计时不比：设备不同，2080 Ti 106.8 ms，5090 32.8 ms |
| 5 | a6 rep01 三帧三态能量（fp64，h 0.5 Å） | ΔU_rf 相对差 1.6e-14、1.6e-13、6.1e-13 |
| 6 | 画图入口 `scripts/build_paper_figs_v06.py` | `v06_fig2_pb.csv`、`v06_fig3_s4.csv`、`v06_fig5_a6.csv` 与 `docs/paper_assets` **逐字节相同** |

- 正式结果在 5090 上算，回放在 2080 Ti 上，两者的差异 ≤ 6e-13，是归约顺序不同造成的舍入。
- 正式结果中，fd 和 grid 两项是用修复前的代码算的。修复只影响 fp32，不改变 fp64 的逐位结果（`../2026-12-06_paper_a6/diag_nan/`），回放也印证了这一点。

## 3. 归档（`archive/` 与 `jaxpbsa_1.3.0_paper_v0.6_archive.tar.gz`）

- 由 `make_archive.py` 生成：208 个文件，解压后 5.4 MB，tar.gz 4.2 MB，sha256 `e2b20e013bb7eaa902c2a5561ebd60cffa1fdb6cfd3f8266d36ce179994e6edf`。`archive/MANIFEST.sha256` 已逐个校验，全部 OK。
- 第一次打包漏了 `compare_replay.json`；删掉这份刚生成的归档后重打。
- 内容：
  - `inputs/`：
    - S4 配体、复合物两帧的 PQR 与位移方向（npy）；
    - a6 的 18 帧坐标（Å）、电荷、mbondi2 半径、受体/配体下标（npz）；
    - 帧清单、窗口统计，以及第一版等时间选帧的清单。
  - `configs/settings.json`：模型、网格（h 0.5 Å 的原点、形状、间距）、方向定义、a6 选帧规则。
  - `outputs/`：
    - 论文第 1–3 组的原始 JSON 与日志：S4 fulda、S4 冒烟、a6 fulda、fp32 NaN 诊断、物理测试、5090 重测、CI 摘要与 JUnit；
    - S4-1 两个 APBS 目录，只取 `report.json`、`apbs.in`、`apbs.log`、`mol.pqr`，不含 DX；
    - `summary.{md,json}`；
    - `docs/paper_assets/v06_*`。
  - `entries/`：运行、汇总、回填、画图、作业与回放脚本（`s4_paper.py`、`a6_frames.py`、`a6_rf.py`、`summarize.py`、`fill_draft.py`、`apbs_compare.py`、`build_paper_figs_v06.py`、`benchmark_v3.py`、`ci_local.sh`、`diag_total.py`、`run_apbs.sh`、`replay_entry.py`、`run_replay.sh`、`compare_replay.py`、`make_archive.py`）。
  - `release/`：wheel 与 sdist。
  - `replay/`：本次回放的全部输出和 `compare_replay.json`。
- 不在归档里、留在项目目录的：
  - MD 轨迹和 a6 的 setup（`system.xml`、prmtop）。a6 回放和 `a6_rf.py` 需要它们来取电荷、半径；归档里已经存了导出的值。
  - `data/prepared/S4`（`load_canonical` 用）。归档里已存 PQR。
  - APBS 的 DX 场。
  - 1.0 评分路径与队列的产物。
- 没有公开存档，也没有 DOI。

## 4. 回填

- 审阅稿 R-1 的 PENDING 框改为结果，SI K.3 同步更新。
- 本目录 README、CHANGELOG、STATE、计划、commit 草稿 #25 也已更新。
