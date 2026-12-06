# JAXPBSA 3.0 M07：PB 解的隐式微分（2026-12-05，181 CPU）

计划：`docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-m07.md`。代码：`jaxpbsa/autodiff/implicit.py`（`implicit_solve`）。

做法：`jax.custom_jvp` 包住 `Lowered.solve`；切线方程 K v̇ = −∂F/∂f·ḟ（K = A + κ̄² f′(u*)）用
`custom_linear_solve`（对称、可转置）求，PCG 用 K 的 Jacobi / MG。前向（jvp）直接用该规则，反向（grad）由
JAX 转置得到。不用 `custom_root`：它的 tangent_solve 拿不到 u*，不能构造 K 的预条件器（JAX 0.10.2
`lax/control_flow/solves.py:50-121`）。

| 检查（fp64，33³ h=0.5，dipole q=+1/−0.6） | 结果 |
|---|---|
| 观测量 Σ q_i·B4u(r_i)（非能量）的反向梯度 vs 中心差分，npb zero 与 lin sdh | 误差随 δ² 下降；R、radii 在 δ=1e-5 ≤ 5.5e-8（梯度 0.5–60），q 在 δ=1e-4 ≤ 5.4e-10（梯度 696） |
| 前向 JVP vs 反向梯度点积 | 相对差 ≤ 8.4e-15 |
| 经隐式解的 ΔJ* 全梯度 vs M06 包络力 | ≤ 8.8e-14（max\|F\| 5.7） |
| 线性：对 b、ε 面、κ̄²、壳层的梯度 vs 2.0 `solve_state_diff` | ≤ 1.4e-20（相对） |
| 充电积分 J*(1) = ∫₀¹ c·Σ b·u(tb) dt（NPB 零边界，J* = 232.717 kT） | Gauss–Legendre 2/4/6 点：6.2e-10 / 6.1e-16 / 1.2e-16 |

证据：`probe_m07.py` / `probe_m07.json` / `probe_m07.log`。测试：`tests/test_v3_m07.py`（8），与 M01–M06 同批
37 passed（`pytest_m01_m07.log`，268 s）。

限制：切线与转置求解的收敛状态没有返回，`grad_valid` 只反映前向求解。
