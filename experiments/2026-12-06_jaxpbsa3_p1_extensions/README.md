# JAXPBSA 3.0 P1 扩展（2026-12-06，181 CPU fp64）

用户原话（2026-12-06）："可以"（回应"要继续做第 8–9 项吗？"）。计划：`docs/superpowers/plans/2026-12-06-jaxpbsa-3-0-p1-extensions.md`。

探针与数据放在各自里程碑的实验目录：
- 1–3 项：`experiments/2026-12-05_jaxpbsa3_m11/`
- 第 4 项：`experiments/2026-12-05_jaxpbsa3_m10/`

## 1. Thole 阻尼（`PolModel(dipole_damping="thole", thole_a=0.39)`；`probe_thole.*`）

- 定义：AMOEBA 式 λ3 = 1 − e^{−x}，x = a r³/√(α_iα_j)。
- 实现：取 φ′ = −λ3/r²，再由同一个标量泛函导出电荷–偶极与偶极–偶极块（`thole_kernel`）。电荷–电荷块仍按 `damping`（高斯 / 点）。

| 检查 | 结果 |
|---|---|
| 稠密 Hessian 的偶极块 vs 显式 (3λ5 r̂r̂ − λ3 I)/r³ | 1.0e-15 |
| 轴向 Applequist 对 vs μ = αE/(1 − α T∥)（r = 1.1 / 1.5 / 2.0 Å） | ≤ 1.5e-16 |
| r = 1.1 Å、α = 1 Å³ 近距对的稠密最小约化特征值 | 点偶极 −167（灾难），Thole +231（稳定） |
| 互易 k·∂μ*/∂χ + (∂q*/∂E)ᵀ（电荷 + Thole 偶极） | 6.9e-14 |
| 投影 CG vs 稠密 KKT（4 分子团簇） | 1.0e-13 |

## 2. 周期 QEq（`polarization.PeriodicQEq`；`probe_periodic_qeq.*`）

- 高斯电荷的周期库仑能 = 点电荷周期和（PME 或稠密 Ewald 参考）+ 近程修正 k qᵢqⱼ[erf(r/σᵢⱼ) − 1]/r（截断内最小像对）。
- 截断处的误差界 `erfc_tail_bound` 只报告。求解用投影 CG；力与晶胞导数用包络。
- 体系：6 个水样分子，三斜盒，α = 0.6，r_c = 6 Å。

| 检查 | 结果 |
|---|---|
| 稠密 Ewald 参考：投影 CG vs 稠密 KKT | 2.2e-16 |
| PME K32 p6 vs 参考 | 电荷 2.2e-7，能量相对 5.8e-7，力 2.9e-5（力量级 4.2） |
| PME K48 p8 vs 参考 | 电荷 9.6e-9，能量 3.4e-9，力 3.8e-6 |
| 分组电中性（CG） | 8e-17 |
| 力 / 晶胞导数（笛卡尔）vs 中心差分 | 2.3e-9 / 1.6e-9 |
| 大盒真空极限（ε′ = 1）vs 开放边界 QEq（M11），L = 20 / 30 / 45 Å | 5.8e-5 / 7.5e-6 / 9.9e-7（约 L⁻⁵） |
| 近程修正截断界（r_c = 6 Å） | 3.5e-12 kcal/mol |

## 3. QEq + 线性 PB 的 dq*/dR 与 HVP（`polarization.pb_coupling.make_qeq_pb_implicit`；`probe_qeq_pb_implicit.*`）

- U_PB 用 `make_implicit_energy`（PB 解经隐式解）。QEq 的投影 CG 包进 `custom_jvp`，切线用 `custom_linear_solve`。
- 体系：1 个水样分子，净电荷 0.2，33³ 网格，h = 0.5 Å，0.15 M sdh，ε_in = 1，PCG tol 1e-12。

| 检查 | 结果 |
|---|---|
| 能量、电荷 vs 包络版 `make_qeq_pb` | 1.1e-14、1.1e-15 |
| 坐标梯度 vs 包络力 | 2.0e-14 |
| dq*/dR·t vs 中心差分 | 1.0e-10（量级 0.044） |
| HVP vs 包络力的中心差分 | 3.9e-7（HVP 量级 27） |
| 耗时（含编译，负载约 25） | 前向 165 s、梯度 373 s、jvp 206 s、HVP 456 s |

计算量大，测试 `test_qeq_pb_implicit_derivatives` 设为慢测试（`JAXPBSA_SLOW=1` 才跑），不进常规全套。

## 4. 单元格邻居表（`particle.cell_neighbor_pairs`；`probe_cell_list.*`）

- 按分数坐标分格，格数由具体晶胞算出，固定容量。
- 溢出包括三种：对数超容量、某格超容量、某方向格数 < 3。都只报告，不拦运行。
- 每格容量不给时，按当前坐标自动取。

| 检查 | 结果 |
|---|---|
| 三斜盒 N = 500 / 3000，r_c = 9 Å：对集合 vs 稠密建表 | 完全一致（6954 / 250799 对），PME 能量差 0 |
| 每格容量 2、格数 < 3 | 都报 overflow |
| 第一次探针：每格容量手填 64（N = 3000 不够） | 报 overflow，能量差 1.8%，说明溢出必须报。改为自动容量后一致 |
| 计时（立方盒，ρ ≈ 0.1/Å³） | N = 3000：单元格 0.23 s、稠密 0.19 s（31 Å 盒每向只 3 格，单元格法没有优势）；N = 30000：单元格 1.1 s（稠密要 9e8 次距离判断，未跑） |

## 不做的两项（理由见计划）

- 偶极进 PB：需要新的网格离散（撒点偶极），而且没有现成的独立参考。
- PB 与粒子法的 Ewald 分裂：3.0 的 PB 是非周期 Dirichlet 盒，粒子法是周期的，二者没有共同的边界条件；要先有周期 PB。
