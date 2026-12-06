# JAXPBSA 3.0 M13：连续参数路径与参数反演（2026-12-05，181 CPU fp64）

计划：`docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-m13.md`。代码：`jaxpbsa/paths/`（`make_path_derivatives`、系综统计）、
`jaxpbsa/inverse/`（`ChargeParam`、`RadiusParam`、`make_energy_fit`、`make_force_fit`、`sensitivity_svd`）、
`jaxpbsa/autodiff/implicit.py` 新增 `make_implicit_energy`（U 经隐式解，任意阶可微）。

| 检查（33³ h=0.5，PCG tol 1e-12，`probe_m13.*`） | 结果 |
|---|---|
| 电荷缩放路径 q(λ)=λq（线性）：U=λ²U(1)、dU=2λU(1)、d²U=2U(1) | 相对误差 ≤ 3.7e-15 |
| 一般路径（坐标、电荷、半径同时变）vs λ 中心差分（lin sdh 与 npb zero） | 随 δ² 下降；δ=1e-4：dU 4.8e-8，d²U 1.1e-6（d²U ≈ −59） |
| 能量拟合梯度 vs θ 中心差分（δ=1e-5） | 电荷参数 1.7e-7（梯度 ~1.1e3），半径参数 5.9e-8 |
| 力拟合梯度（混合二阶导数，两层反向穿过隐式解） | 能跑通；vs 中心差分 9.3e-8 |
| 合成数据恢复：3 原子、4 构象，真电荷 (0.6, −0.9, 0.3)，起点 (0.3, −0.5, 0.2)，总电荷约束 | L-BFGS-B 21 次求值、90 s，恢复误差 3.4e-15；能量预测对 θ 的雅可比奇异值 51.5 / 8.5 |

测试：`tests/test_v3_m13.py` 7 passed（`pytest_m13.log`，305 s）。

范围说明：路径导数是固定构象上的静电导数；`ensemble.py` 只对已给样本求 ⟨∂U⟩、⟨∂²U⟩ − βVar、β²Cov，不冒充完整自由能（总稿 §12）。模型参数 ε_in、ε_out、盐浓度在 `PBModel` 里是静态量，本步不对它们求导。
