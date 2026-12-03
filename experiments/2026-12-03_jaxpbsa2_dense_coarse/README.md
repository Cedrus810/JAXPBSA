# JAXPBSA 2.0 Task 3.10 第二项门控：纯 JAX 稠密粗层尾部

2026-12-03 · 181 RTX 2080 Ti（测前 `nvidia-smi` 无其他计算进程）· `openmm_dev` · `JAX_PLATFORMS=cuda` · fp32；golden 为 CPU fp64。设计：`docs/JAXPBSA_2_0_DESIGN_3_9_TO_4.md` §2.7。用户 2026-12-03 原话："好了我们继续"。

## 做法

`v_cycle` 在第 k≥1 层的初值恒为 0，尾部是该层 RHS 内点到修正内点的线性映射。`multigrid.build_dense_tail` 选最浅的、内点数 ≤ `dense_max_n`（默认 1024）的层 k。它把现有尾部批量作用到单位向量上，得到 n_k×n_k 矩阵；每次求解只构造一次，位置在 PCG 循环外。V-cycle 到第 k 层时改做一次矩阵向量乘，用 `precision=HIGHEST`。

开关是 `SolveConfig.mg_coarse`，默认 `"sweeps"`，即现有行为，不改逐位结果。`PBParams` 和 `make_frame_solver` 都没有改。

## 1. 原语（`primitive.json`）

误差都除以 fp64 逐次光滑结果的峰值。

| 体系 | 稠密层（内点） | 稠密 vs 逐次（fp32） | fp32 逐次 vs fp64 | fp32 稠密 vs fp64 | fp64 稠密 vs 逐次 |
|---|---|---:|---:|---:|---:|
| S4 复合物 | 第 4 层 11×11×13（891） | 4.8e-8 | 2.7e-8 | 3.3e-8 | 3.6e-16 |
| S4 配体 | 第 4 层 13×9×11（693） | 8.0e-8 | 6.0e-8 | 6.0e-8 | 4.5e-16 |
| 单离子 | 第 3 层 9³（343） | 1.5e-8 | 1.8e-8 | 2.1e-8 | 2.7e-17 |

fp64 下两条路径的差在 1e-16 量级，说明两者是同一个映射。fp32 下稠密路径的舍入与现有逐次光滑同一量级。

| 体系 | 尾部 逐次→稠密（ms） | V-cycle 逐次→稠密（ms） | 构造矩阵（ms，每次求解一次） |
|---|---|---|---:|
| S4 复合物 | 0.282→0.118 | 2.462→2.293 | 1.99 |
| S4 配体 | 0.303→0.135 | 2.123→1.902 | 1.23 |
| 单离子 | 0.309→0.134 | 0.580→0.300 | 0.76 |

## 2. 端到端 `solve_state`（`sweeps.json`、`dense.json`，两个进程分别跑）

| 体系 | 迭代 | 真残差 | ΔG_PB 逐次 / 稠密（kcal/mol） | 溶剂态 PDE 逐次→稠密（ms） |
|---|---|---|---|---|
| S4 复合物 161×161×193 | 9 / 9 | 3.03e-6 / 3.03e-6 | −979.442065 / −979.442146 | 34.31→33.70（−1.8%） |
| S4 配体 193×129×161 | 8 / 8 | 2.63e-6 / 2.63e-6 | −586.216923 / −586.216922 | 22.41→21.38（−4.6%） |
| 单离子 65³ | 6 / 6 | 1.88e-6 / 1.88e-6 | −88.275953 / −88.275953 | 3.59→2.56（−29%） |

- 三个体系都收敛。
- 峰值显存两种模式相同，都是 566,532,352 B（累计峰值，由第一个体系决定）。
- ΔG 最大差 8.1e-5 kcal/mol（S4 复合物，相对 8e-8）。

## 3. CPU fp64 golden（`golden_dense.json`）

9 例中只有 `dipole_mg_refpcg` 走 MG。它在 dense 下迭代 6 = 6，g_pb 与录制值各位相同，relres 差 4.6e-18（相对约 1e-12）。其余 8 例走 Jacobi，不经过该路径，结果与录制值相同。

**更正（2026-12-03）**：前一版写"各项一致"时漏看了 `u_sum`。中性偶极的电势和录制值 −2.18e-11，dense 下 −1.46e-11，差 7.3e-12，相当于 1.2e-15·‖u‖₂，是纯舍入。改默认后 `tests/test_pb_golden.py` 因 atol=1e-12 失败；这个 atol 比求和的舍入噪声还紧，已改为 1e-8·‖u‖₂（依据写在测试注释里）。改后 golden 通过。

## 4. 稠密化后还剩多少（`tail_after_dense.json`，S4 复合物）

| | ms |
|---|---:|
| 第 1 层起的尾部，逐次 | 0.711 |
| 第 1 层起的尾部，稠密（第 4 层起） | 0.420 |
| 第 1 层同尺寸拷贝（派发下限参照） | 0.114 |

第 1 层起的尾部仍比派发下限高约 0.3 ms，主要在第 1–3 层。第 3 层内点有 8303 个，fp32 矩阵约 276 MB，不能再往上稠密化。

估算：PCG 每次迭代一次 V-cycle，S4 复合物共 9 次迭代。如果 CUDA 尾部能把第 1–3 层压到派发下限，每次求解最多再省约 3 ms，约占 PDE 的 9%、完整单帧的 6%。这是上限，没有测过。

## 5. 结论

- 稠密尾部数值上等价：迭代数、真残差相同，ΔG 相对差 ≤ 8e-8。三个体系的 PDE 都更快，S4 复合物只快 1.8%，因为每次求解约 2 ms 的构造开销抵掉了大部分收益。
- 门控（§2.7 (1)）：粗层尾部没有降到派发下限附近，第 1–3 层还剩约 0.3 ms/V-cycle。按设计应进入 (2) CUDA 尾部，可得收益上限约为 S4 复合物 PDE 的 9%。
- 是否把 `mg_coarse="dense"` 设为默认、是否做 CUDA 尾部，交用户决定。

## 6. 用户决定与采用（2026-12-03）

用户原话："可以 但是标一下"。按此执行两件事：

1. **改默认（标注：结果不再与此前逐位相同）**：`PBParams.mg_coarse`、`SolveConfig.mg_coarse` 默认改为 `"dense"`，`solvent_config` 与 gap 参考态的 `reference_config` 都会传入。`multigrid.make_preconditioner` 本身的默认仍是 `"sweeps"`，所以 `nonlinear.py`、`gauss_selfcorr.py` 不受影响。要复现旧结果，设 `mg_coarse="sweeps"`。代码注释、CHANGELOG、`tests/test_pb_golden.py` 文首都写了这条标注。
2. **CUDA 粗层尾部不做（标注）**：收益上限约为 S4 复合物 PDE 的 9%，这是估算，没有测过。设计稿 §2.7 (2) 保留为候选，不实施。

采用后核实：

- **生产入口**（`frame_default.json`，S4 复合物，`make_frame_solver`，两种模式交替各 30 次）：默认值确为 `"dense"`。完整单帧中位数 dense 48.53 ms、sweeps 48.97 ms（−0.9%）；g_pb −979.442146 / −979.442065；两者都收敛。第一次只跑 7 次、两种模式先后执行，中位数反而是 dense 更慢（51.95 / 49.06 ms），最小值是 dense 更快，两者矛盾，作废后改为交替执行。
- **CPU 测试**：`test_pb_multigrid`、`test_pb_single_state`、`test_pb_golden`、`test_pb_standalone`、`test_pb_batch`、`test_pb` 共 51 passed。其中 golden 是修正 `u_sum` 容差后重跑通过的。

## 文件

- `dense_coarse.py`：`primitive` / `sweeps` / `dense` 三种模式。
- `tail_after_dense.py`：稠密化后的尾部计时。
- `frame_default.py`：生产入口下新默认与 sweeps 的完整单帧（交替 30 次）。
- `golden_dense.py`：golden 9 例在 dense 下运行；只在本进程包装 `energy.solvent_config`，不改库代码。
- `*.json`：结果。
- `u_*.npy`：端到端的势场，共 89 MB，不提交。
