# JAXPBSA 3.0 GPU 基准（2026-12-05，fulda RTX 5090；冒烟 183 RTX 2080 Ti）

用户原话（2026-12-05）："可以  修一修 然后跑"。

**这批结果决定什么**：
1. 3.0 在 GPU 上的实际速度（总稿 §20"CPU 或 GPU 上收敛"一项的 GPU 部分）；
2. Fast32 的误差和速度是否够用，从而决定 Mixed 精度要不要做（整体收口时留下的待定项）。

## 运行

- 机器：fulda，RTX 5090 32 GB，`openmm_dev`（只运行），`JAX_PLATFORMS=cuda`、`XLA_PYTHON_CLIENT_PREALLOCATE=false`。开跑前 GPU 空闲（`fulda_5090/nvidia_smi_start.txt`）。
- 脚本：`fulda_5090/run_all.sh`。每个（体系, 精度）单独一个进程，已有 JSON 的跳过，可续跑。PID 记在 `pids.txt`。
- 命令：`scripts/benchmark_v3.py`。fp64 用 tol 1e-6 并保存力；fp32 用 tol 1e-5，并用 `--ref-json` 对照同体系的 fp64 结果。每项 3 次稳态取中位数，计时都等设备完成（`block_until_ready`）。
- 模型：spl4 电荷 + spl4 表面（w = 0.03 nm），ε_in = 1、ε_out = 78.54，0.15 M 线性盐；溶剂态 sdh 边界，参考态库仑边界。
- 第二次运行（`progress.log`）13:17–13:19，共 2 分钟，各步 rc = 0，日志里没有 Traceback 和 OOM。

## 更正（2026-12-05 当天）：此前全部 3.0 计时用的是 Jacobi PCG

- 剖析（`profile/`，183 2080 Ti，S4 复合物 fp32）：两次求解占 92%（溶剂态 207 ms、参考态 346 ms，总 603 ms）。
- 原因：2.0 `SolveConfig` 的默认是 `use_mg=False`，3.0 的 `Engine` 默认配置和 `benchmark_v3.py` 都没有开 MG。2.0 的帧求解器是显式开了 MG 的。
- 开 MG 后，两态各迭代 8 次和 5 次，总时间 103 ms（`profile_183_f32_mg.json`）。
- 已改：`Engine` 默认 `SolveConfig(tol=1e-8, max_iter=20000, use_mg=True)`；`benchmark_v3.py` 默认开 MG，`--no-mg` 可复现旧口径；`Engine.energy_and_forces` 输出迭代数。
- 5090 用 MG 重跑（第三次运行，13 步全部 rc = 0）。下面"结果（MG）"是当前数字。原来的 Jacobi 数字保留在"结果（Jacobi，第二次运行）"，对应 `fulda_5090/attempt2_jacobi/`。

## 参考态改用 DST（第四次运行，当前数字）

- 参考态是均匀介电、无盐的线性问题，3.0 `Lowered.solve` 遇到这种问题时改用 2.0 的 DST 直接解（2026-12-05）。
- 状态由真残差判定：relres = ‖F(u)‖/‖b‖。偶极上 DST 的相对残差是 2e-15，PCG+MG 是 4e-11；两种解的最大差 2e-9 kT/e（`profile/check_dst_ref.json`）。
- 切线和伴随求解仍走 PCG + MG。
- 2080 Ti 剖析（`profile/profile_183_f32_mg_dst.json`）：参考态求解 21.3 → 4.1 ms，总时间 103 → 90.5 ms。
- 5090（`fulda_5090/*.json`；上一轮 MG 结果移到 `attempt3_mg_pcgref/`）：

| 体系 | 精度 | 迭代（溶剂/参考） | energy+forces 稳态 | HVP 稳态 | 峰值显存 | fp32 vs fp64 |
|---|---|---|---:|---:|---:|---|
| dipole 33³ | fp64 | 8 / 0 | 3.9 ms | 7.7 ms | 0.21 GB | — |
|  | fp32 | 7 / 0 | 1.8 ms | 3.1 ms | 1.05 GB* | 能量 1.2e-7，力 / max\|F\| 4.5e-6 |
| S4 配体 97³ | fp64 | 9 / 0 | 14.8 ms | 32.4 ms | 0.71 GB | — |
|  | fp32 | 8 / 0 | 4.0 ms | 7.7 ms | 1.05 GB* | 能量 2.3e-7，力 2.2e-5 |
| S4 复合物 161×161×193 | fp64 | 9 / 0 | 168 ms | 289 ms | 5.24 GB | — |
|  | fp32 | 8 / 0 | **25.5 ms** | **50.9 ms** | 2.07 GB | 能量 2.2e-6，力 2.7e-5 |

## 批量（未完成清单第 5 项；`scripts/benchmark_v3_batch.py`，fp32，每个批大小单独一个进程）

| 体系 | B | 每批稳态 | 每样本 | 峰值显存 |
|---|---:|---:|---:|---:|
| S4 配体 97³ | 1 | 4.1 ms | 4.1 ms | 1.05 GB* |
|  | 2 | 6.4 ms | 3.2 ms | 0.38 GB |
|  | 4 | 14.0 ms | 3.5 ms | 0.77 GB |
|  | 8 | 26.4 ms | 3.3 ms | 1.52 GB |
| S4 复合物 161×161×193 | 1 | 26.7 ms | 26.7 ms | 1.31 GB |
|  | 2 | 52.9 ms | 26.5 ms | 2.54 GB |
|  | 4 | 107 ms | 26.8 ms | 4.98 GB |

- 复合物单个样本已经占满 GPU，批量没有提速；显存约 1.25 GB/样本，按线性外推 32 GB 卡约能放 24 个（未实测）。
- 配体 B ≥ 2 时每样本约快 20%；显存约 0.19 GB/样本。
- 全部样本有效。批内最慢的样本决定迭代轮数。
- \* B = 1 的小体系峰值（1.05 GB）比 B = 2 时还高（0.38 GB）。这和单体系基准里小体系 fp32 峰值偏高是同一现象，像编译或自动调优时的临时分配，原因没查。

## 结果（MG，PCG 参考态，第三次运行，`fulda_5090/attempt3_mg_pcgref/`）

| 体系 | 网格 | 精度 | 迭代（溶剂/参考） | energy+forces 稳态 | HVP 稳态 | 冷启动 | 峰值显存 | fp32 vs fp64 |
|---|---|---|---|---:|---:|---:|---:|---|
| dipole | 33³ | fp64 | 8 / 6 | 4.8 ms | 8.0 ms | 6.7 s | 0.21 GB | — |
|  |  | fp32 | 7 / 5 | 2.6 ms | 3.7 ms | 7.2 s | 1.05 GB* | 能量 2.6e-7，力 / max\|F\| 1.6e-5 |
| S4 配体 | 97³ | fp64 | 9 / 7 | 17.4 ms | 34.2 ms | 8.0 s | 0.65 GB | — |
|  |  | fp32 | 8 / 6 | 4.9 ms | 8.1 ms | 8.2 s | 1.05 GB* | 能量 1.7e-7，力 2.1e-5 |
| S4 复合物（1835 原子） | 161×161×193 | fp64 | 9 / 6 | 178 ms | 296 ms | 13.6 s | 4.81 GB | — |
|  |  | fp32 | 8 / 5 | **27.7 ms** | **50.2 ms** | 11.4 s | 1.85 GB | 能量 1.1e-6，力 4.1e-5（绝对 0.047 kJ/mol/nm） |

181 CPU fp64，MG（`cpu_181_mg/`，负载约 25）：dipole 0.20 s；S4 配体 1.35 s（Jacobi 时为 7.26 s），HVP 2.71 s。

## 结果（Jacobi，第二次运行，`fulda_5090/attempt2_jacobi/`）

| 体系 | 网格 | 精度 | energy+forces 稳态 | HVP 稳态 | 冷启动（含编译） | 峰值显存 | fp32 vs fp64 |
|---|---|---|---:|---:|---:|---:|---|
| dipole（2 原子） | 33³ | fp64 | 9.1 ms | 17.2 ms | 3.7 s | 0.23 GB | — |
|  |  | fp32 | 4.1 ms | 7.7 ms | 3.8 s | 1.13 GB* | 能量 1.2e-7，力 / max\|F\| 2.1e-5 |
| S4 配体（180 原子） | 97³ | fp64 | 47.2 ms | 92.0 ms | 4.3 s | 0.67 GB | — |
|  |  | fp32 | 16.6 ms | 30.4 ms | 4.5 s | 1.13 GB* | 能量 9.7e-7，力 2.4e-5 |
| S4 复合物（1835 原子） | 161×161×193 | fp64 | 517 ms | 917 ms | 9.4 s | 5.15 GB | — |
|  |  | fp32 | 137 ms | 247 ms | 9.5 s | 1.96 GB | 能量 5.6e-8，力 8.2e-5（绝对 0.095 kJ/mol/nm） |

\* 小体系 fp32 的峰值显存比 fp64 还高（1.13 GB 对 0.23 GB），原因没有查。`peak_bytes_in_use` 包含编译/自动调优时的临时缓冲，所以小体系的峰值不代表求解本身。

- 加速比（fp32 相对 fp64，Jacobi 口径）：dipole 2.2×，S4 配体 2.8×，S4 复合物 3.8×。MG 口径下为 1.9× / 3.6× / 6.4×。
- 与 181 CPU fp64 相比（M09 基准，负载约 37）：S4 配体 energy+forces 7.26 s → 5090 fp64 47 ms。
- 183 冒烟（2080 Ti，`smoke_183/`）：S4 配体 fp64 222 ms、fp32 97 ms；fp32 误差与 5090 一致。

## 修复（这批运行之前和之间）

1. **fp32 路径被提升成 fp64**（`experiments/2026-12-05_jaxpbsa3_consolidation/diag_f64_ops*.log`）：
   - 2.0 `pb/boundary.py:sdh_boundary_values` 里的 `jnp.eye(3)` 没带 dtype，在 x64 下是 fp64，把整个 sdh 边界都提升了。改为跟随输入 dtype。
   - 3.0 `lower.py` 的边界点和盒面权重是 numpy fp64 常量，改为转成输入 dtype。
   - 两处在 fp64 路径下数值都不变。修后 fp32 路径的能量和力都是 fp32。剩下的 f64 只是弱类型常数和"整数下标转浮点"的中间量（电荷映射、表面图），结果仍是 fp32。
2. **S4 复合物 OOM**（`fulda_5090/attempt1/large_f64.log`）：
   - 现象：参考态库仑边界对坐标反向求导时，分块求和把每一块的 [S, 128, 3] 中间量都存了下来，一次分配 7.49 GiB 失败（N = 1835，S = 174082，15 块）。
   - 修法：3.0 `functional/lower.py` 新增 `_blocked_atom_sum`，每块 `jax.checkpoint`，反向时重算。库仑和 mdh 边界都改走它。与 2.0 的 `coulomb_boundary_values` / `mdh_boundary_values` 相比，取值和梯度逐位相同（`check_blocked_sum.log`）。2.0 文件没改。
3. **运行脚本的返回码**：第一次运行把失败记成了 `rc=0`，因为 `echo "$(date) rc=$?"` 里的 `$(date)` 先把 `$?` 重置成了 0。已改为命令后立即 `rc=$?`。第一次运行的全部输出保留在 `fulda_5090/attempt1/`。

4. **非有限输入的判定**：
   - 现象：修 OOM 后本机重跑 3.0 全套时，`test_failure_injection` 失败。NaN 坐标下参考态报 STAGNATED，不是 NONFINITE（`pytest_v3_all.log` 第一次运行）。
   - 原因：NaN 坐标在电荷映射（转成整数下标）和边界求和（`max(NaN, 1e-8)`）里变成了有限的垃圾值，不传成 NaN。实测 2.0 和 3.0 的边界和都给出 0 个 NaN。以前能报 NONFINITE 是碰巧，两种写法为什么在这里不同没有查。
   - 修法：`engine/result.py` 新增 `finite_inputs` / `with_input_check`。包络能量/力和 HVP 诊断在入口检查坐标、电荷、半径；有非有限值时状态码为 NONFINITE，`grad_valid` / `forward_valid` 为假。`Engine.solve` 返回原始求解结果，不加这层检查。

修复后本机重跑：3.0 全套 89 passed（`pytest_v3_all.log`，1520 s）；2.0 边界相关测试 121 passed（`pytest_2_0_boundary.log`）。

## 结论

- **Mixed 精度不做**（Claude 定，用户可推翻）：
  - Fast32 在三个体系上能量误差 ≤ 1e-6、力误差 ≤ 8e-5（相对最大力），速度 2.2–3.8×。
  - 这个误差比离散误差小三个数量级以上：h = 0.05 nm 时单离子 egg-box 伪力约 270 kJ/mol/nm，S4 复合物 fp32 的力误差是 0.095。
  - Mixed 的意义是在 fp32 速度下拿到 fp64 精度，但这里的精度瓶颈在网格，不在浮点。
- **与 2.0 的口径差别**（剖析见上方"更正"）：2.0 在 5090 上的 S4 复合物单帧是 10.3 ms（RESULTS §33，能量），3.0 fp32 开 MG 后的 energy+forces 是 27.7 ms。两者仍不可直接比较：
  - 3.0 多算了力；
  - 3.0 用 spl4 表面，2.0 默认是 binary；
  - 3.0 的参考态用库仑边界与盒外场能，2.0 用 DST。
  
  在 2080 Ti 上开 MG 后剩余的耗时：两次求解 52 ms；参考态库仑边界及其梯度（壳层与盒面，checkpoint 重算）约 57 ms。
