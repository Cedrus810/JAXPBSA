# JAXPBSA 3.0 M09：Engine 公开 API、capabilities、文档、基准（2026-12-05，181 CPU fp64）

计划：`docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-m09.md`。代码：`jaxpbsa/engine/api.py`（`Engine`、`Grid`、`pb_model`）；
用法文档：`docs/JAXPBSA_3_0_USAGE.md`；基准脚本：`scripts/benchmark_v3.py`。

## 检查（`probe_m09.py/.json`；33³ h=0.05 nm，dipole；lin sdh 与 npb zero）

| 项 | 结果 |
|---|---|
| 单位：能量、力 vs 内部函数 × 4.184 / 41.84 | 逐位相等；HVP 差 ≤ 9.1e-13（max 5.2e4） |
| 包络力 vs −jax.grad(engine.energy)（伴随） | ≤ 7.7e-12 kJ/mol/nm（max\|F\| 259）；能量相对差 ≤ 6.2e-16 |
| padding（多一个被掩蔽原子） | 能量差 0，力差 ≤ 5.7e-14，HVP 差 ≤ 7.3e-12，padding 原子力 0 |

## 本步修的问题

- 循环导入：`functional.lower` → `engine.result` 触发 `engine/__init__` → `api` → `autodiff` → `functional`。`Engine/Grid/pb_model` 改为延迟导入。
- padding 与 sdh：sdh 多极中心是坐标范围中点（APBS Valist），padding 坐标会移动它（实测能量差 0.16 kJ/mol、力差 0.67）。改为内部把 padding 坐标取成第一个真实原子的坐标；坐标重复让 min/max 梯度在重复值间平分，第一次修正后仍差 0.007，最终按线性映射 P 的链式法则还原（力取 Pᵀ·F，HVP 取 Pᵀ·H·P）。

## 基准（`benchmark_cpu.json`，tol 1e-6，本机负载约 37）

| 体系 | 网格 | energy+forces 冷 / 稳态中位数 | HVP 冷 / 稳态中位数 | 相对残差 |
|---|---|---|---|---|
| dipole（2 原子） | 33³ | 7.62 / 0.197 s | 16.57 / 0.404 s | ≤ 1.0e-6 |
| S4 配体（180 原子） | 97³ | 16.02 / 7.26 s | 32.37 / 14.11 s | ≤ 9.7e-7 |

CPU 上 `peak_bytes` 为 null。S4 复合物（161×161×193）与 GPU 计时未跑：需要用户指定节点并说"跑"（全局规则 §4）。

测试：`tests/test_v3_m09.py`（7）。3.0 全部测试 55 passed（`pytest_v3_all.log`，639 s）。

**2026-12-05 更正（同日稍后）**：这里的 CPU 基准（S4 配体 7.26 s 等）用的是 Jacobi PCG。原因是 3.0 `Engine` 的默认 `SolveConfig` 沿用了 2.0 的 `use_mg=False`。`Engine` 现在默认开 MG，同一体系 181 CPU 为 1.35 s。见 `experiments/2026-12-05_jaxpbsa3_gpu/README.md`。
