# 2026-12-06 JAXPBSA 3.0 小尾巴：周期 QEq 隐式导数、参考态库仑边界梯度提速

来源：`docs/JAXPBSA_3_0_STATE.md` §8 第 3 项。用户 2026-12-06 原话："好的 让我们继续"。

## 1. 周期 QEq 的隐式导数（`PeriodicQEq.make_energy`）

- 写法：q* 经隐式解，复用 `polarization/pb_coupling._qsolve`（投影 CG 包在 custom_jvp 里，切线用同一投影 CG，
  `custom_linear_solve`）。邻居表按调用时的坐标建好后固定（整数，切线为零），与包络版 `energy_and_forces` 一致。
  返回 fn(coords, box, params, Q) → (E, q*, status)；对坐标、晶胞、参数、Q 都可求任意阶导数。
- 探针 `probe_periodic_qeq_implicit.py` → `.json`：6 个水分子，三斜盒，`tol=1e-13`，181 CPU fp64。

| 量 | 稠密 Ewald 参考 | PME（K48，p8） |
|---|---:|---:|
| 能量、q* 对包络版 | 0、0 | 0、0 |
| ∂E/∂R 对包络力（量级 4.2） | 7.5e-15 | 7.1e-15 |
| ∂E/∂box 对包络 | 9.5e-18 | 9.5e-18 |
| dq*/dR 对中心差分（h=1e-5，量级 0.30） | 3.4e-10 | 3.4e-10 |
| dq*/dbox 对中心差分（量级 5.7e-5） | 4.0e-12 | 7.5e-12 |
| dq*/dR 的分组和 | 2.8e-17 | 1.1e-16 |
| HVP 对包络力差分（量级 12.5） | 3.0e-8 | 3.0e-8 |
| 18×18 Hessian 块不对称（量级 5.7） | 1.4e-14 | 8.9e-15 |
| 用时 | 165 s | 255 s |

- 测试：`tests/test_v3_m11.py::test_periodic_qeq_implicit`（PME 行 × 10），`pytest_periodic.log` 2 passed（190 s）。

## 2. 参考态库仑边界的梯度提速（`functional/coulomb_fast.py`）

### 问题

S4 复合物（N = 1835，壳层 174 082 点，盒面 176 134 点）的参考态用库仑边界与盒外场能。2026-12-05 剖析里，这两项的梯度约占 2080 Ti fp32 energy+forces 90 ms 中的 57 ms（`../2026-12-05_jaxpbsa3_gpu/README.md`）。

### 改法（只改库仑边界 κ = 0 的分支，mdh / sdh / dh 不动）

- 壳层边界值 `coulomb_sum(points, coords, q)` 写成 custom_jvp。取值的分块和求和顺序与 `_blocked_atom_sum` 相同，**逐位相同**。切线用闭式式子 Ġ = Σ[q̇/d + q (p − r)·ṙ/d³]，按 [原子块, 点] 的布局写，每块 checkpoint；反向由 JAX 自动转置，变成沿点的那一维（最后一维）的行归约。
- 盒外场能 W̃ = Σ_面 Σ_p w G ∂_nG 写成标量 custom_jvp。规则里用闭式式子一遍算出 ∂W̃/∂r 和 ∂W̃/∂q，同样是 [原子块, 点] 布局的行归约。前缀常数 −ε_out l_B/(8π ε_in²) 留在外面，ε 的参数梯度照常经过前缀。
- 两者都是 custom_jvp，不是 custom_vjp，所以 jvp、grad、HVP（jvp of grad）都能用；二阶量由自动微分穿过闭式式子得到。
- `lower.py` 的 `boundary_values` 和 `exterior_energy`，在 `boundary == "coulomb"` 时改调这两个函数。2.0 文件没改。

### 中间尝试（记录，没有采用）

183 2080 Ti fp32，S4 复合物，单项计时（`bench_coulomb_fast.py`）：

| 版本 | 壳层梯度 | 盒外场能梯度 | 盒外场能 HVP | 文件 |
|---|---:|---:|---:|---|
| 原写法 | 16.6 ms | 32.4 ms | 63.3 ms | 各 json 的 old 列 |
| 闭式，[点, 原子块, 3] 布局沿点求和 | 12.2 | 31.9 | 46.4 | `bench_183_f32.json` |
| 闭式，沿点的求和写成矩阵乘 | 9.4 | 26.6 | 58.3 | `bench_183_f32_mm.json` |
| **闭式，[原子块, 点] 布局行归约（采用）** | **9.7** | **17.4** | **33.4** | `bench_183_f32_rows.json` |

前两种慢的原因是要先在显存里生成 [S, 128, 3] 或 [S, 3B] 的中间量再求和。

### 数值

- fp64（181 CPU，`check_cpu_f64_rows.json`）：壳层取值逐位相同。梯度、HVP、盒外场能取值和梯度的相对差都 ≤ 8.4e-16（S4 配体）或 ≤ 5.0e-16（偶极）。
- fp32（183 GPU）：相对差 ≤ 5e-7。整条力的新旧相对差是 2.0e-6（`diag_total_183.json`）。同一写法重复跑，能量本身就在 −8812.333 到 −8812.353 之间浮动，这是 GPU 归约顺序不固定造成的，所以这个差是 fp32 噪声。

### 总时间（`diag_total.py` → `diag_total_183.json`，同一进程新旧交替各两次，183 2080 Ti fp32，S4 复合物，tol 1e-5，MG）

| | energy+forces | HVP |
|---|---:|---:|
| 原写法 | 90.0 / 90.0 ms | 194.9 / 194.9 ms |
| 新写法 | **75.1 / 75.4 ms** | **164.3 / 164.3 ms** |

- 单项（`diag_closure_183.json`）：盒外场能对坐标的梯度 12.6 ms，壳层边界梯度 8.8 ms。q 作闭包常量或作参数没有差别。
- `profile_v3.py` 在同一进程里串着测十几个阶段，改后总时间测出 95 ms（`profile_183_f32_after.json`），单项也偏高。以 `diag_total` 的交替对照为准；profile 为什么偏高没有查。
- 5090 上没有重测。

### 测试

- `tests/test_v3_coulomb_fast.py`：壳层取值逐位相同；梯度、HVP、盒外场能对原写法（small_dipole 行 × 10）；对点坐标的切线（`probe_points_tangent.json` × 10）。
- `pytest_coulomb_fast.log`：3 passed（37 s）。对点坐标的切线实测 6.2e-16（`probe_points_tangent.json`）。
- 3.0 全套回归 `pytest_v3_all.log`：**100 passed, 1 skipped**（2313 s，181 CPU，fp64）。这次的全套在新增 `test_v3_coulomb_fast.py` 之前启动，所以不包含它；它单独跑过。跳过的是慢测试 `test_qeq_pb_implicit_derivatives`。M03/M06 里与 2.0 力路径对照的测试都通过了。

## 3. 2.0 全套回归（用户 2026-12-06："1 你跑起回归 然后就disown 就行了"）

- 命令与范围同 M00（`docs/JAXPBSA_3_0_M00_BASELINE.md` §2，27 个文件），181 CPU 后台脱离会话运行，PID 见 `pids.txt`。
- 结果 `pytest_2_0_regression.log`：**258 passed，701.78 s，rc=0**，与 M00 基线（258 passed）相同。这次覆盖了 `pb/boundary.py` 的两处改动和 3.0 新增代码。

## 4. 5090 重测（用户 2026-12-06："fulda 你赶快测"）

- **这批结果决定什么**：3.0.0 USAGE 对外写的 5090 基准数字；确认库仑边界提速在 5090 上成立。
- 运行：fulda RTX 5090，开跑前 GPU 空闲（`fulda_5090/nvidia_smi_start.txt`）。脚本 `fulda_5090/run_all.sh`，口径同 `../2026-12-05_jaxpbsa3_gpu/fulda_5090/run_all.sh`（不含批量）。run_all.sh 的 PID 是 4185268：ssh 没有返回，PID 是在 fulda 上用 ps 确认的。16:02:56–16:13:36，各步 rc = 0（`progress.log`）。
- 同一进程新旧交替（`diag_total_5090.json`，S4 复合物 fp32）：energy+forces 新 19.4 / 19.5 ms，旧 25.7 / 25.7 ms；HVP 新 42.6 / 42.6 ms，旧 50.9 / 50.9 ms。新旧力的相对差 3.3e-6。旧写法 25.7 ms 与 12-05 基准的 25.5 ms 一致。
- 基准（`benchmark_v3.py`，3 次稳态中位数；峰值显存单位 GiB，与 12-05 表相同）：

| 体系 | 精度 | energy+forces 12-05 → 12-06 | HVP 12-05 → 12-06 | 峰值显存 | 迭代（溶剂/参考） |
|---|---|---:|---:|---:|---|
| dipole 33³ | fp64 | 3.9 → 3.0 ms | 7.7 → 5.5 ms | 0.21 | 8 / 0 |
|  | fp32 | 1.8 → 1.8 | 3.1 → 3.3 | 1.03 | 7 / 0 |
| S4 配体 97³ | fp64 | 14.8 → 12.4 | 32.4 → 30.5 | 0.69 | 9 / 0 |
|  | fp32 | 4.0 → 3.8 | 7.7 → 7.6 | 1.05 | 8 / 0 |
| S4 复合物 161×161×193 | fp64 | **168 → 114.5** | **289 → 245** | 5.24 | 9 / 0 |
|  | fp32 | **25.5 → 19.3** | **50.9 → 42.4** | 2.07 | 8 / 0 |

- fp32 对 fp64：能量 ≤ 2.2e-6，力 / max|F| ≤ 2.7e-5，与 12-05 相同。
- 峰值显存没变：峰值不在边界梯度这一步。
- GPU 共用核查（2026-12-06 19:40）：本节 16:02–16:13 的计时期间，fulda 上另一项目（afir_mc）没有在跑：它的 `tips` 从 16:54 开始，`brainstorm` 从 19:22 开始。详见 `../2026-12-06_paper_s4/README.md` 末节。
