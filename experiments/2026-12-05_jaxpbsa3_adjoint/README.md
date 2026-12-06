# 伴随求解状态（2026-12-05，181 CPU fp64）

用户原话（2026-12-05）："可以顺着这个慢慢做"（未完成清单第 3 项）。总稿 §7.3 要求输出 adjoint residual。

**问题**：`jax.grad(engine.energy)` 穿过 `implicit_solve` 时，伴随方程在 `custom_linear_solve` 的转置里解，状态码带不出来。

**做法**：新增两个函数。
- `autodiff.implicit.energy_adjoint_report(L, fields_fn, x, cfg)`：用同一算符、同一预条件、同一 tol 显式再解一次伴随方程 K λ = F(u*)（右端是前向残差，内点），返回状态码、相对残差、迭代数，以及梯度修正项 +c·λᵀF_x。
- `Engine.energy_grad_report(system)`：对两态各做一次，修正项换算成 kJ/mol/nm，并给出 `adjoint_valid`。

修正项应等于（隐式梯度 − 包络梯度），所以这份报告可以自检。

**结果**（`probe_adjoint.py` → `probe_adjoint.json`；偶极 33³，MG）：

| 模型，前向 tol | 隐式 − 包络（最大，kJ/mol/nm） | 修正项 | 两者之差 | 伴随状态 |
|---|---|---|---|---|
| 线性 sdh，1e-4 | 0.0456 | 0.0456 | 3.7e-12 | 收敛 |
| 线性 sdh，1e-6 | 2.68e-4 | 2.68e-4 | 3.0e-11 | 收敛 |
| 线性 sdh，1e-10 | 2.32e-8 | 2.36e-8 | 3.3e-10 | 收敛 |
| NPB sdh，1e-4 | 0.0270 | 0.0270 | 3.3e-12 | 收敛 |
| NPB sdh，1e-6 | 3.06e-4 | 3.06e-4 | 5.2e-11 | 收敛 |
| NPB sdh，1e-10 | 2.25e-8 | 2.28e-8 | 3.2e-10 | 收敛 |

- 隐式梯度与包络梯度之差随前向 tol 变化，量级约为 tol × 最大力（最大力 259）。伴随项是一个只在前向未完全收敛时才出现的小修正。
- 前向 tol 1e-10 时，伴随的相对残差约 1e-6，但仍判为收敛：右端（前向残差）很小，`pcg_solve` 按绝对容差 atol = 1e-12 判收敛（2.0 求解器的既有判据，未改）。
- 失败注入：max_iter = 2 时 `adjoint_valid = False`。

**过程**：第一版修正项的符号写反了，探针显示差值正好是两倍。重新推导 J_u·u_x = (−cF)ᵀ(−K⁻¹F_x) = +c·λᵀF_x 后改正（`probe_adjoint.log` 是改正后的运行）。

测试：`test_energy_grad_report_explains_implicit_minus_envelope`（`pytest_adjoint.log`）。

**仍未覆盖**：极化（M11）和 PB 联合的隐式梯度没有对应的报告；任意观测量（非能量）的伴随，右端不是前向残差，这里的方法不适用。
