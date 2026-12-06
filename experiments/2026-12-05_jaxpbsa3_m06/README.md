# JAXPBSA 3.0 M06：包络定理能量与力（2026-12-05，181 CPU）

计划：`docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-m06.md`。代码：`jaxpbsa/autodiff/envelope.py`、`jaxpbsa/functional/surface.py`；
`PBModel` 增加 `boundary="coulomb"` 与 `reference()`。

## 1. 结果

| 项 | 结果 | 文件 |
|---|---|---|
| 对 2.0 伴随路径（zero/zero，线性，tol 1e-12） | dipole：能量相对差 6.3e-10，力差 6.7e-8（max\|F\| 5.74）；ion：3.7e-10，4.2e-6（max\|F\| 1.98）。差值来自 2.0 照搬 APBS 的 spl4 求值噪声（§2） | `probe_m06_stable.json` |
| 中心差分（dipole；lin sdh/coulomb、npb zero） | R、radii 的误差随 δ² 下降到 δ=1e-5：≤ 1.6e-8 kcal/mol/Å；q（δ=1e-4）≤ 5.5e-10 | 同上 |
| 残差律（dipole，参考 tol 1e-12） | tol 1e-4/1e-6/1e-8：包络误差 1.31e-3 / 7.30e-6 / 1.11e-7，伴随 1.31e-3 / 7.30e-6 / 1.10e-7；同一 tol 下两者精度相同 | 同上 |
| S4 配体计时（97³，fp64，tol 1e-6，spl4/spl4，zero/zero，稳态 3 次中位数） | 2.0 伴随 10.70 s，3.0 包络 5.74 s（**1.87×**）；首次调用 42.8 → 9.0 s；迭代数相同（231/274）；能量差 1.2e-7 kcal/mol（−625.914），力差 7.2e-8（max\|F\| 35.1） | `time_s4_ligand.json` |
| 测试 | `test_v3_m06`（6）+ M01–M04 共 29 passed | `pytest_m01_m06.log` |

计时时机器负载 14.9（其他用户进程），两条路径在同一进程中依次测。

## 2. spl4 表面求值噪声（本轮发现与处理）

- 现象：3.0 包络能量与 2.0 在单离子上差 4.3e-8 kcal/mol，且不随 tol 变化（`probe_ion_conv.log`）。逐态比较两边的解一致到 2e-13（`probe_ion_states.log`），jit 与 eager 求解也一致（`probe_jit_energy.log`）；差在构图：同一函数在不同编译图里，spl4 面因子差 1.4e-9、可及度差 1.2e-7（`probe_spl4_noise.log`），J 对 ε 不是驻值，场差一阶进入能量。spl2 只差 4e-16。
- 原因：APBS（以及 2.0 为逐位对拍照搬的 `pb/surface_spline.py:73`）把七次多项式按 d 的单项式幂和求值，有消去误差。它与七次 smoothstep t⁴(35 − 84t + 70t² − 20t³) 是同一多项式：R=1.2/2.0/4.0（w=0.3）与 R=2.0（w=0.1）上最大差 9.1e-11 / 2.0e-9 / 2.2e-7 / 2.9e-6（`probe_spl4_smoothstep.log`）。
- 处理（细化稿 §6.3 预留的"只影响 3.0 新路径"）：`functional/surface.py` 按 t 求值，其余逻辑同 2.0。jit 内外构图差降到 ≤ 9.4e-15（`probe_stable_noise.log`），有限差分误差下限从约 1e-6 降到约 1e-8。2.0 的模块未改，APBS 对拍继续走 2.0。
- 第一次修改尝试（只把包络函数里的离散场改成算一次）没有改变结果，原因判断错误；保留"场只算一次"的写法，因为求解与能量本来就应用同一份场。

## 3. 操作记录

- `probe_m06.log` 是改用稳定表面前的结果（有限差分下限约 1e-6）；`probe_m06_stable.log` 是之后的结果。脚本固定写 `probe_m06.json`，第二次运行覆盖了它，所以 `probe_m06.json` 与 `probe_m06_stable.json` 内容相同（2026-12-05 `cmp` 核对），都是稳定表面后的结果；改前的数值只在 `probe_m06.log` 里。测试容差按稳定表面后的结果。
