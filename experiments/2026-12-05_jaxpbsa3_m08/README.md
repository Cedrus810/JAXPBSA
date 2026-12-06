# JAXPBSA 3.0 M08：约化 Hessian–向量积（2026-12-05，181 CPU）

计划：`docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-m08.md`。代码：`jaxpbsa/autodiff/hvp.py`（`make_hvp`）。

做法：H ẋ = jvp(x ↦ ∂J/∂x |_{u*(x)})，u*(x) 用 M07 `implicit_solve`，u̇ = −K⁻¹F_x ẋ 就是约化 Hessian 的 Schur 项；每个方向一次切线 PCG，
多方向 vmap、原解只算一次；只对 `capabilities()["hvp"]`（spl4 电荷 + spl4 表面）开放，否则构造时报错。

| 检查（fp64，33³ h=0.5，dipole q=+1/−0.6） | 结果 |
|---|---|
| spl4 表面（稳定求值 + log 空间连乘）二阶方向导数 vs 一阶导中心差分（细化稿 §6.3 第 1 步） | 误差随 δ² 下降到 δ=1e-6：1.6e-8（d2 = −108.1）；过渡带最小表面因子 1.2e-11，没有不稳定 |
| HVP vs 包络力中心差分（lin sdh/coulomb、npb zero；坐标 + 电荷方向） | δ=1e-5：坐标分量 ≤ 4.1e-7（max\|Hc\| 43），电荷分量 ≤ 3.2e-8；仍随 δ² 下降 |
| 6×6 坐标 Hessian 对称性 | 7.4e-14 / 4.9e-14 |
| `jax.jvp(jax.grad(ΔJ 经 implicit_solve))` | 能跑通，与 HVP 差 ≤ 4.6e-14 |
| 6×6 Hessian 特征值 | 有负值（−56.9 … 44.3），反应场能量对坐标不是凸函数，属正常 |

时间：probe 里 HVP 稳态 1.08 / 1.17 s（含两态原解与切线解）；对比的"能量与力 5.4 s"包含首次编译，不能比，不报告。

测试：`tests/test_v3_m08.py`（6），与 M01–M07 同批 43 passed（`pytest_m01_m08.log`，424 s）。证据：`probe_m08.py` / `.json` / `.log`。
