# JAXPBSA 2.0 收尾 A.2：RTX 5090 上的 GPU 证据（2026-12-04，fulda）

用户 2026-12-04 原话："开始  fulda 给你玩收尾"。对应 STATE §7 的 A.2（GPU 证据），其结果决定 A.1（是否做原生 CUDA 算子）与 A.3（4.3 新预条件器有无收益）。

- 机器：fulda，RTX 5090 32 GB，`openmm_dev`（只运行），`JAX_PLATFORMS=cuda`、`XLA_PYTHON_CLIENT_PREALLOCATE=false`，fp32。开跑前 GPU 空闲（`nvidia_smi_start.txt`）。
- 运行：`run_all.sh`（顺序单进程，setsid；PID 见 `pids.txt`），17:28–17:45 共 16.5 分钟，各步 rc=0，日志无 Traceback（`progress.log`、`t*.log`）。

## T1：S4 TripletSolver 单帧，重构前后对照（GPU fp32）

`s4_variant.py`：重构前代码快照 `experiments/2026-12-01_jaxpbsa2_phase1/jaxpbsa_before/` 与当前仓库；当前仓库分别用 `mg_coarse="sweeps"`（2026-12-03 前的粗层）与默认 `"dense"`。

| 运行 | ΔG_PB | G_C | G_R | G_L | 迭代 |
|---|---|---|---|---|---|
| 重构前 #1 | 852.2277072180199 | −967.0500269737971 | −1231.734434835653 | −587.543299356164 | [9, 9, 8] |
| 重构前 #2 | 852.2274232683884 | −967.050334122437 | −1231.7344580346614 | −587.543299356164 | [9, 9, 8] |
| 重构后 sweeps #1 | 852.2274690134091 | −967.050334122437 | −1231.7344580346614 | −587.5433451011846 | [9, 9, 8] |
| 重构后 sweeps #2 | 852.2274232683884 | −967.050334122437 | −1231.7344580346614 | −587.543299356164 | [9, 9, 8] |
| 重构后 dense（默认） | 852.2274310792469 | −967.0503954409172 | −1231.734500620593 | −587.5433258995711 | [9, 9, 8] |

- **GPU fp32 本身运行间不逐位重复**：同一重构前代码两次运行 ΔG 差 2.84e-4 kcal/mol（G_C 差 3.07e-4）。
- 重构后 sweeps #2 与重构前 #2 四项**逐位相同**；sweeps #1 只在 G_L 差 4.6e-5。即重构前后在 GPU 上的差异不超过 GPU 自身的运行间差异。
- dense 默认与 sweeps 的 ΔG 差 8e-6，同样在运行间差异之内；迭代数全部相同、全部收敛。
- 与 181 CPU fp32（852.2305105484191，Phase 1 README）相比 GPU ΔG 低 3.0e-3（相对 3.6e-6）。

## T2：分阶段 profiling（`profile/report.json`，`scripts/profile_pb2.py`）

| 体系 | 预条件 | 网格 | 迭代 | 完整单帧稳态 | 最大三项（占分阶段合计） |
|---|---|---|---:|---:|---|
| S4 复合物 h 0.5 | MG | 161×161×193 | 9 | **10.29 ms** | 溶剂 PDE 7.56 ms（63%）、构图 1.18（10%）、参考态 DST 1.03（9%） |
| S4 复合物 h 0.5 | Jacobi | 同上 | 193 | 41.97 ms | PDE 39.60（91%） |
| S4 配体 h 0.25 | MG | 193×129×161 | 8 | **18.01 ms** | PDE 5.42（42%）、**构图 4.52（35%）**、DST 0.95（7%） |
| S4 配体 h 0.25 | Jacobi | 同上 | 315 | 66.40 ms | PDE 53.90（89%） |
| 单离子 h 0.5 | MG | 65³ | 6 | 1.54 ms | PDE 1.24（32%）、构图 0.52、MG 建层 0.48 |
| 单离子 h 0.5 | Jacobi | 65³ | 109 | 3.56 ms | PDE 3.11（67%） |

对照 2080 Ti（`experiments/2026-12-03_jaxpbsa2_dense_coarse/`）：S4 复合物整帧 48.53 → 10.29 ms。5090 上 MG-PCG 仍是 S4 复合物的主项；配体紧盒上构图（含 ion dilation）占到 35%。

## T3：可替换预条件器（`precond/report.json`、`precond_peak_*/report.json`，`scripts/benchmark_preconditioners.py`）

19 个冻结问题（`experiments/2026-12-03_jaxpbsa2_frozen_problems/`）× Jacobi/MG/Chebyshev/DST，fp32，tol 1e-6，每例 5 次稳态中位数。

- **0/19 失败**（四种方法）；迭代 Jacobi 127–301、MG 7–15、Chebyshev 5–9、DST 21–56；相对 fp64 参考解最大 L2 误差 2.29e-6 / 9.50e-7 / 1.85e-6 / 2.34e-6。
- 稳态几何平均（相对 MG）：Jacobi 0.252×、Chebyshev 0.612×、DST 0.508×。分组：ion 0.258/0.603/0.560，dipole 0.309/0.669/0.517，S4 配体 0.206/0.545/0.484。**MG 在每一组都最快。**
- S4 复合物（唯一大网格）：MG 11.00 ms、Chebyshev 14.21、DST 32.32、Jacobi 51.55。CPU 上 Chebyshev 曾快 6.7%（4.3 README），GPU 上不成立。
- 峰值显存（S4 复合物，各方法单独进程，`peak_bytes_in_use`）：Jacobi 366 MiB、MG 495、Chebyshev 508、DST 488。
- 注意：`setup_s`（MG 17–34 s、Chebyshev 27 s）是基准脚本在 jit 外逐操作构造预条件器的时间，不是生产路径（生产路径构造在 jit 内）；不据此比较。

## 结论（交用户决定的部分见 STATE §7）

- Phase 1 “重构前后一致”在 GPU fp32 上成立（差异 ≤ GPU 自身运行间差异）；dense 默认同样在噪声内。
- A.3：GPU 上也没有新预条件器超过 MG——维持 MG 默认，Chebyshev/DST 只作 API 与对照。
- A.1：5090 上 S4 复合物 PDE 7.56 ms/帧（9 次迭代），配体紧盒构图 4.52 ms/帧，是剩余的两个热点；是否写 CUDA 由用户定。
- 未做：3.9 批处理的 GPU 峰值显存与默认 chunk（单个 S4 复合物 MG 求解峰值 495 MiB 可作上限参考，未实测 vmap 批）。
