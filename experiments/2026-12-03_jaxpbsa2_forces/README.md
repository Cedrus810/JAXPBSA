# JAXPBSA 2.0 Phase 4.2：坐标导数与原子力

2026-12-03 · 181 CPU · fp64 · `JAX_PLATFORMS=cpu`

## 实现范围

- 新入口：`jaxpbsa/pb/forces.py` 的 `make_force_solver` / `solve_forces`，从 `jaxpbsa.pb` 导出。
- 支持 `surface="gaussian"`、`chgm="spl2"/"spl4"`、线性 PB。
- 溶剂边界支持 `zero`、`dh_netcharge`、`mdh`、`sdh`；参考边界支持 `zero`、`coulomb`。
- 两态都用 `solve_state_diff`；返回 `force_kcal_mol_A = -dG/dx`、`energy_kcal_mol` 与收敛诊断。
- `binary`、`fraction`、`gaussian_gap` 明确拒绝：当前表面含二值栅格化，不能提供光滑坐标力。
- **2026-12-03 验收修复**：`gauss_selfcorr=True`（`PBParams` 默认）时力路径原会把按 spl0 标定、对坐标只连续的自项修正加进 spl2/spl4 能量（单离子 h=0.5 实测能量 −328.50→−1133.12 kcal/mol，跨格子中点 x=0.25 力 +103.2→−104.9 kcal/mol/Å）。改为 `make_force_solver` 拒绝 `gauss_selfcorr=True`，删去力能量中的修正项；新增拒绝测试，`test_pb_forces` 13 passed。
- 新增向量化 B-spline 分配/插值；spl2 使用体积能，spl4 使用与分配互为伴随的 B-spline 点能量，避免三线性插值破坏 C³ 力。

## 有限差分验证

`tests/test_pb_forces.py` 12 passed：

- ion、dipole × spl2/spl4，所有坐标分量与中心差分一致。
- `dh_netcharge`、`mdh`、`sdh` 坐标相关边界。
- S4 配体（180 原子，h=1.0，49×33×49）抽查 4 个坐标分量。
- 非光滑表面、非线性和 spl0 的拒绝路径。

代表结果：

| 算例 | 最大绝对差（kcal/mol/Å） |
|---|---:|
| ion spl2 | 3.1e-7 |
| ion spl4 | 1.2e-8 |
| dipole spl2 | 2.3e-7 |
| dipole spl4 | 2.4e-8 |
| S4 配体抽查 | 1.4e-9 |

## B-spline 节点导数修复

首轮平移诊断发现 spl2 在恰好落在 B-spline 节点时，`jnp.where`/`abs` 的自动微分会选中错误单侧分支，导致配分函数梯度不为零。为 spl2/spl4 权重注册了与 APBS `dbspline2/dbspline4` 一致的 `custom_jvp`；原语前值保持不变，节点处导数正确。新增节点配分函数梯度回归测试。

## 平移不变性诊断

孤立偶极，gaussian + spl2，溶剂/参考均为零边界。脚本：`scripts/check_pb_force_translation.py`；机器可读结果：`translation.json`。

| h（Å） | 网格 | max\|F_i\| | \|ΣF\|/max\|F_i\| |
|---|---|---:|---:|
| 1.0 | 33³ | 121.451 | 3.85e-15 |
| 0.5 | 49³ | 211.338 | 9.32e-15 |
| 0.25 | 97³ | 310.273 | 1.51e-14 |

三个网格都收敛；净力接近舍入噪声。按设计只记录，不设门槛。

## 限制

- Gaussian 密度在 3σ 紧凑截断处不连续；有限差分不能跨越截断边界。S4 配体原子 90 的 x/z 分量附近存在这种格点，测试改取远离截断的原子。
- 当前 GCS 表面由二值 `rasterize_spheres` 构成，`gaussian_gap` 的坐标梯度恒为 0，不能作为光滑力模型。
- 本阶段只与有限差分比较；APBS `calcforce comps` 对拍等 `srfm spl2/spl4` 完成后进行。
