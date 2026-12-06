# JAXPBSA 2.0 Phase 4.4：派生场 `write lap/edens/ndens/qdens`（及 `smol/sspl/vdw/ivdw`）细化计划

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans。

> **状态（2026-12-04）：完成。** 对拍 5 例全部一致，见 RESULTS §31、对拍 README §15。实施偏差：对拍只用 `srfm mol`（spline 表面的派生场公式相同，只是 ε/κ 来源不同，未单独跑）；单元测试 1 例几何写错（腰部点 (0,1.5,0) 实际探针可达），改为 (0,1.0,0)。

2026-12-04 · 接设计稿 `docs/JAXPBSA_2_0_DESIGN_3_9_TO_4.md` §6 表“派生场”行、附录 §4 `write` 各行。用户 2026-12-04 原话："可以   开干"（回应“下一步建议派生场”）。

**范围**：`lap`、`edens`、`ndens`、`qdens` 四个派生场；它们依赖的 APBS 可及度函数（`Vacc_ivdwAcc`、`Vacc_vdwAcc`、`Vacc_molAcc`、`Vacc_splineAcc`）实现后，`write smol/sspl/vdw/ivdw` 只是同一函数在节点上取值，一并放开。

## 1. APBS 定义（快照源码，2026-12-04 已读）

`mg/vpmg.c:917-1170` `Vpmg_fillArray`；写出参数 `routines.c:2815-2935`。节点坐标 `i·h + xmin`。

| 场 | 源码定义 | 备注 |
|---|---|---|
| `lap` | 内点 `Vgrid_curvature(cflag=1)` = (u_xx + u_yy + u_zz)/**3**（`vgrid.c:481-560`，各方向三点二阶差分，取值经 `Vgrid_value`）；壳层 0 | 是三个二阶导数的**平均**，不是 ∇²u |
| `edens` | ε(x)·\|∇u\|²，ε = ε_p + (ε_s − ε_p)·`Vacc_molAcc`(x, srad)；∇u 由 `Vgrid_gradient`（`vgrid.c:561-`）：两侧都在网格内用中心差分，否则单侧 | 附录 §4 写的是 −∇·ε∇φ，**源码实际是 ε\|∇u\|²**，以源码为准 |
| `ndens` | `ivdwAcc(x, maxIonRadius) == 1` 的节点：npbe Σ_l c_l·Vcap_exp(−q_l u)，lpbe Σ_l c_l(1 − q_l u + ½q_l²u²)；否则 0。单位 M | `Vcap_exp` 截断 ±85 |
| `qdens` | 同上，各项再乘 q_l | |
| `vdw` | `Vacc_vdwAcc`（`vacc.c:299`）：任一原子 d² < R² → 0，否则 1 | |
| `ivdw` | `Vacc_ivdwAcc(x, maxIonRadius)`（`vacc.c:329`, `78-147`）：任一原子 d² < (R + r)² → 0 | |
| `smol` | `Vacc_molAcc(x, srad)`（`vacc.c:630-693`）：ivdw(srad) = 1 → 1；vdw = 0 → 0；否则 `Vacc_fastMolAcc`：距本格子原子的任一 SAS 点 d² < srad² → 1，否则 0 | SAS 点同 3.2 `surface_mol.sas_points`；`fastMolAcc` 只查 Vclist 所在格子的原子，先按全部原子的几何判据实现，有差异再查 Vclist |
| `sspl` | `Vacc_splineAcc(x, swin, 0)`（`vacc.c:460-580`）：逐原子 `Vacc_splineAccAtom`（spl2 三次）连乘，值 < VSMALL 即返回 | 与 4.4 `srfm spl2` 用的同一单原子函数，但这里按距离（非距离²）比较且带 VSMALL 容差 |

## 2. 实施

- 新建 `jaxpbsa/apbs/derived.py`（主机端 numpy fp64）：`vdw_acc`、`ivdw_acc`、`mol_acc`、`spline_acc`、`lap_field`、`edens_field`、`ion_density_fields(u, coords, radii, grid, ions, equation)`。
- `apbs/input.py`：`_PH1_WRITES` 增加上述 8 种（dx 格式）；`lap/edens/ndens/qdens` 需要电势，`mg-dummy` 下列为未支持；`mg-auto` 暂只放开已有的种类。
- `apbs/run.py`：mg-manual 写出分支按种类调用；npbe 时 ndens/qdens 用 npbe 公式。

## 3. 测试与对拍

**单元测试（`tests/test_apbs_derived.py`，先写）**
1. `lap`：u = 二次多项式时内点等于 (∂²u 之和)/3 精确；壳层为 0。
2. `edens`：线性 u 时内点 = ε·\|g\|²；壳层单侧差分。
3. `ndens/qdens`：零盐为 0；1:1 lpbe 在 u = 0 处 ndens = 2c、qdens = 0；npbe 与 lpbe 在小 u 处一致到 O(u³)。
4. `vdw/ivdw/smol`：单原子与双原子的取等边界（d² 恰为阈值）按严格小于。

**APBS 3.4.1 对拍**（181 CPU）：dipole、s4lig × `srfm mol` × lpbe/npbe × 0.15 M 1:1，以及 dipole 零盐；APBS 同时写出全部 8 种，JAX 用 `run_input(..., constants="apbs")`。
- 可及度图（vdw/ivdw/smol）：逐点相同数（0/1 应完全相同；不同处给出到阈值的距离，同 3.2 的取等分析）；`sspl` 逐点差 ≤ DX 精度。
- 派生场（lap/edens/ndens/qdens）：最大差/峰值（判据沿用场容差口径 ≤ 1e-5；派生场是势的差分，误差按势误差的放大估计，先报告再冻结）。
- 另做“固定电势”检验：把 APBS 写出的 pot.dx 喂给本方派生场公式，与 APBS 写出的派生场比较，隔离公式差与势差（DX 7 位精度为下限）。

## 4. 完成条件与文档

- 单元测试通过；对拍全部报告，判据冻结并写明依据；不一致先定位到第一处不同。
- 文档：对拍 README §15、STATE、CHANGELOG、RESULTS 新节、设计稿 §6、附录 §4 `edens` 行注明源码定义、ledger、commit 草稿。
