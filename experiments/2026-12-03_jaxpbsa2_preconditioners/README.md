# JAXPBSA 2.0 Phase 4.3 可替换预条件器基准

2026-12-03 · 181 CPU · fp32 · 真残差 tol=1e-6 · 每个算例稳态计时 3 次取中位数

## 1. 范围与复现

在 `../2026-12-03_jaxpbsa2_frozen_problems/` 的 19 个冻结离散问题上比较：

- Jacobi-PCG（现有基线）；
- 现有几何 MG-PCG（dense 粗层尾部）；
- 对称 Chebyshev V-cycle（`degree=4, alpha=2.5, coarse_degree=20`）；
- 常系数 DST-I 预条件器（面系数调和平均 ε̄、内部 κ̄² 均值）。

参考解为冻结问题集中的 fp64 MG-PCG dense、tol=1e-12 解。所有方法使用同一 `pcg_solve`、同一真残差判据、同一初值和 `max_iter=5000`。

```bash
PYTHONUNBUFFERED=1 JAX_PLATFORMS=cpu \
  /home/ruigengji/miniforge3/envs/openmm_dev/bin/python \
  scripts/benchmark_preconditioners.py \
  --methods jacobi mg chebyshev dst --reps 3

/home/ruigengji/miniforge3/envs/openmm_dev/bin/python \
  scripts/summarize_preconditioners.py \
  --out experiments/2026-12-03_jaxpbsa2_preconditioners/summary.json
```

机器可读结果：`report.json`（19 cases × 4 methods = 76 行）与 `summary.json`。NPZ 不纳入 commit 草稿。

## 2. 全量结果

| 方法 | 失败 | 迭代数 min / 中位 / max | 稳态中位数范围（s） | 最大真残差 | 最大相对 L2 误差 | 最大绝对误差 |
|---|---:|---:|---:|---:|---:|---:|
| Jacobi | 0/19 | 127 / 170 / 301 | 0.2485–8.2619 | 9.94e-7 | 2.29e-6 | 1.21e-3 |
| MG | 0/19 | 7 / 8 / 15 | 0.0711–3.0499 | 1.00e-6 | 9.48e-7 | 1.40e-3 |
| Chebyshev | 0/19 | 5 / 6 / 9 | 0.0976–2.8465 | 9.92e-7 | 1.84e-6 | 1.61e-3 |
| DST | 0/19 | 21 / 28 / 56 | 0.4955–24.3276 | 9.58e-7 | 2.34e-6 | 1.17e-3 |

按每个算例的稳态时间比再做几何平均：

| 方法 | 相对 Jacobi | 相对 MG |
|---|---:|---:|
| Jacobi | 1.00× | 0.269× |
| **MG** | **3.71×** | **1.00×** |
| Chebyshev | 2.83× | 0.763× |
| DST | 0.483× | 0.130× |

Chebyshev 的迭代数最少，但每次 V-cycle 更贵；除单个 S4 复合物算例外，稳态时间均慢于现有 MG。DST 在本组变系数问题上明显慢于 MG 和 Chebyshev。

## 3. 分组结果

| 分组 | n | Jacobi 稳态中位数（s） | MG（s） | Chebyshev（s） | DST（s） |
|---|---:|---:|---:|---:|---:|
| ion/dipole 65³ | 12 | 0.2950 | **0.0833** | 0.1095 | 0.6166 |
| S4 配体 97³ | 6 | 1.5246 | **0.3461** | 0.4722 | 2.7363 |
| S4 复合物 161×161×193 | 1 | 8.2619 | 3.0499 | **2.8465** | 24.3276 |

S4 复合物上 Chebyshev 比 MG 快约 6.7%，但只有一个算例，且相对 fp64 参考解的 L2 误差更大（1.84e-6 vs 7.13e-7）；不足以改变默认路径。S4 配体上 MG 比 Chebyshev 快约 36%。

## 4. 结论

1. **现有 MG 仍是本冻结集上最稳妥的默认预条件器**：19/19 收敛，迭代数 7–15，相对 Jacobi 的稳态几何平均加速 3.71×。
2. **Chebyshev 有更低的迭代数，但没有可复现的稳态时间收益**：相对 MG 几何平均 0.763×（慢约 31%）。保留为新 API，不接入默认路径。
3. **DST 预条件器在本组变系数 PB 问题上没有性能收益**：相对 Jacobi 0.483×，相对 MG 0.130×。保留为独立候选/对照。
4. **不继续实施算子依赖插值 MG**：前两个新候选没有超过现有 MG，当前证据不支持投入最大的第三项实现。
5. 四种方法的解误差均处于 fp32 + tol=1e-6 的同一量级；没有观察到某一方法在参考解误差上的系统性优势。

## 5. 限制与后续

- 本轮只测 CPU；没有 GPU 时间或 GPU 峰值显存结论。
- CPU JAX `memory_stats()` 不提供 `peak_bytes_in_use`，因此 `report.json` 的 `peak_bytes` 为 `null`；主机 RSS 不能按方法拆分，未冒充峰值内存结果。
- 最大 S4 复合物上 MG/Chebyshev 的 setup 分别为 65.86/20.77 s，首次求解分别为 100.65/103.75 s；XLA 对 161×161×193 的 scatter 常量折叠较慢。该成本只反映冷编译，不与稳态时间混用。
- 旧 Chebyshev 配置 `degree=2, alpha=4.0` 在两个离子算例上 5000 迭代不收敛，已作废；默认值改为 `degree=4, alpha=2.5`，本报告全部使用新配置。
- 相关回归：`test_pb_preconditioners`、`test_pb_multigrid`、`test_pb_single_state`、`test_pb_golden`、`test_pb_standalone`、`test_pb` 共 **50 passed**；将收敛测试改为覆盖 Chebyshev 默认参数后，`test_pb_preconditioners` **6 passed**。
