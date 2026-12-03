# JAXPBSA 2.0 Phase 1：单态 PB 核心拆分（Task 1–7）

2026-12-02 · 计划 `docs/superpowers/plans/2026-12-01-jaxpbsa-2-0.md` · 逐步记录见 `ledger.md`

## 改了什么

- 新增 `jaxpbsa/pb/single_state.py`（`PBProblem` / `PBSolution` / `SolveConfig` / `solve_state`）、`assemble.py`（原 `make_frame_solver` 的静态准备与场组装）、`observables.py`（原子势、单态能、反应能）、`standalone.py`（独立数组入口、外部离散图入口）、`nonlinear.py`（从 `energy.py` 原样搬出的 NPB Newton）。
- `make_frame_solver` 改为“组装 → 两次 `solve_state` → 观测量”。`PBParams` 默认值、离散格式和现有函数语义都没改。
- `charges.py` 只新增了 `inside_mask`。

## 现有输出不变的证据

| 对照 | 条件 | 结果 | 文件 |
|---|---|---|---|
| 9 个算例（binary/fraction/gaussian/gaussian_gap/NPB/MG+PCG 参考态/轨迹 warm start/C-R-L 三态） | CPU fp64，重构前录制，`rtol=1e-8`，迭代数要求完全相同 | 重构后通过 | `tests/data/pb_golden_v01.json`、`tests/test_pb_golden.py` |
| S4 `TripletSolver` 单帧 | CPU fp32；重构前从代码快照 `jaxpbsa_before/` 跑，重构后从仓库跑 | **逐位相同**：ΔG_PB 852.2305105484191，G_C −967.0723788404154，G_R −1231.7538030360633，G_L −587.5490863527712，迭代 [9, 9, 8]，收敛 | `s4_before.json`、`s4_after.json` |
| 在线路径测试 `test_online.py` + `test_online_async.py` | CPU | 重构前 31 passed，重构后 31 passed | `online_tests_before.txt`、`online_tests_after.txt` |

S4 对照原计划在 183 GPU 上做，实际在 181 CPU 上做（原因见 `ledger.md` 的 Task 1 Ruling）。181 和 183 共用的 `openmm_dev` 里，`jax_cuda12_plugin` 0.11.1 与 `jaxlib` 0.10.2 不兼容，JAX 只能走 CPU。GPU fp32 路径【未核实】。**更正（2026-12-02）**：上面“JAX 只能走 CPU”是错误结论——2026-12-02 实测（181）：`openmm_dev` 启动时仍打印 `jax_cuda12_plugin` 0.11.1 与 `jaxlib` 0.10.2 不兼容的警告，但 JAX 后端为 `gpu`、设备 `CudaDevice(id=0)`（2080 Ti），GPU 可用；用户 2026-12-02 原话："这个 没问题。。。 我试验过了"。此前“JAX 只能走 CPU”是 Claude 只看警告、未实测得出的错误结论，已更正。 当时 183 进程卡住的原因是 NFS（D 状态），与 GPU 无关。

## 新增检验

- 制造解（`tests/test_pb_manufactured.py`）：
  - 离散制造解：1:80 介电跳变加 κ̄²>0，Jacobi 和 MG 两种预条件都解回 u*，相对误差 < 1e-5。
  - 连续制造解：max 误差 8.32e-3 → 2.08e-3 → 5.18e-4（h = 0.5 → 0.25 → 0.125），比值 4.01 / 4.00，二阶。
- 参考态条件下 DST 与 PCG 解的是同一个方程（`tests/test_pb_single_state.py`）。
- 独立入口：注入外部离散图与自主构图结果一致；网格外原子会计数报告；全零电荷返回零势（`tests/test_pb_standalone.py`）。

## 测试运行

见 `phase1_tests.txt`（Phase 1 相关测试的汇总行）。
