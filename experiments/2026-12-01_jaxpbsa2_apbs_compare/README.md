# JAXPBSA 2.0 与 APBS 3.4.1 对拍（Phase 2，Task 13–14）

2026-12-02 · 计划 `docs/superpowers/plans/2026-12-01-jaxpbsa-2-0.md` Task 13–14 · 脚本 `scripts/apbs_compare.py`

- 参考：APBS 3.4.1，`/home/ruigengji/software/APBS-3.4.1.Linux/bin/apbs`；源码对照快照 `1fcfba717d00e`（3_5_0）。
- 运行：181 CPU，`JAX_PLATFORMS=cpu`，JAX 侧 fp64、PCG tol 1e-10。每个算例 APBS+JAX 合计约 1 分钟。
- 共同条件：`mg-manual`、`lpbe`、`bcfl zero`、`chgm spl0`、`srfm mol`、`srad 1.4`、`pdie 1.0`、`sdie 78.54`、无盐、298.15 K、h = 0.5 Å。
- 每个子目录：`apbs.in`、`mol.pqr`、APBS 写出的 `pot/charge/dielx/diely/dielz.dx`、`apbs.log`、`io.mc`、`report.json`。总量约 205 MB。
- 能量：单态 ½Σqᵢu(rᵢ)，单位 kT。APBS 的 kJ/mol ÷ 2.478957（`vunit.h` 常数）。这是含离散自能的单态总能，不是溶剂化能。

## 1. 单位常数：源项比例 1.0004977

APBS `io.mc`：`zmagic = 7042.98`；JAXPBSA：4π·`BJERRUM_VAC` = 7046.49。两者之比 = 1.0004977。线性方程下势和能量都按这个比例等比放大。

来源（【已核实】，算式可复现）：`jaxpbsa/constants.py` 的 `KT_TO_KCAL = 0.5921868`，除以 R = 0.0019872 kcal/(mol·K)，得 298.00 K；注释写的是 298.15 K。0.15/298 = 5.0e-4，与上面的比例相符。`BJERRUM_VAC = COULOMB_K / KT_TO_KCAL` 继承了这个差。

主工程常数冻结（项目 `CLAUDE.md`），本次不改。用户 2026-12-02 原话："先保持现状"——`KT_TO_KCAL` 不改。下表的“缩放后”指标先按这个比例剥离，再比较。

## 2. 固定离散场（`<case>_fixed`）：JAX 读入 APBS 的 charge/diel 图，同一离散问题

| 量 | ion | dipole | s4lig |
|---|---|---|---|
| 网格：请求 = 实际 | 65³，是 | 65³，是 | 97³，是 |
| 电荷图最大差（e/Å³） | 0.0 | 5.8e-15 | 4.9e-7 |
| APBS 写出的总电荷 / 输入总电荷 | 1.0 / 1.0 | 0.0 / 0.0 | −3.9999995 / −4.0 |
| JAX 迭代 / 相对残差 | 177 / 9.7e-11 | 193 / 9.3e-11 | 477 / 9.5e-11 |
| 原始：全场最大差 / 峰值 | 4.97e-4 | 4.97e-4 | 4.97e-4 |
| 原始：能量差（kT），JAX − APBS | +0.813（1635.72 对 1634.91） | +0.256（514.97 对 514.71） | +7.42（14923.31 对 14915.89） |
| **缩放后**：全场最大差 / 峰值 | 4.0e-7 | 3.8e-7 | 6.3e-7 |
| **缩放后**：界面节点最大差（kT/e） | 2.1e-6 | 1.5e-6 | 9.8e-6 |
| **缩放后**：APBS 势在 JAX 算子下的相对残差 | 8.9e-7 | 5.4e-7 | 1.3e-6 |
| **缩放后**：能量差（kT） | −8.3e-4 | −2.5e-4 | −7.9e-3 |

误差归属：
- **单位常数**：原始差值的全部（约 5.0e-4，§1）。
- **离散与边界**：剥离常数后，APBS 势在 JAX 七点算子、零 Dirichlet 壳层下的相对残差为 5e-7 至 1.3e-6，与 APBS 默认 `etol` 1e-6 同一量级。没有看到 stencil、面介电取舍或壳层处理上的差异。
- **输出**：s4lig 电荷图的 4.9e-7 差和总电荷 −3.9999995 与 DX 只写 6 位有效数字相符。
- **迭代**：剩余的场误差（约 4e-7 至 6e-7 相对）与 APBS 的残差同一量级，归 APBS 的迭代停止精度。JAX 侧解到 1e-10。

## 3. 自主构图（`<case>_self`）：JAX 用 binary SES（探针 1.4 Å，swin 0）从同一 PQR 构图

| 量 | ion | dipole | s4lig |
|---|---|---|---|
| 与 APBS 不同的面介电比例 | 0.035% | 0.042% | 0.25% |
| 缩放后：全场 RMS / 最大差（kT/e） | 0.342 / 23.2 | 0.272 / 22.5 | 0.617 / 62.4 |
| 缩放后：界面节点 RMS / 最大差（kT/e） | 9.68 / 23.2 | 7.31 / 22.5 | 6.43 / 62.4 |
| 缩放后：全场最大差 / 峰值 | 7.1e-3 | 2.0e-2 | 2.1e-2 |
| 缩放后：能量差（kT），JAX − APBS | −0.040 | −0.879 | +3.00 |
| 能量差 / APBS 单态能 | 2.4e-5 | 1.7e-3 | 2.0e-4 |

- 与固定场对比，新增的差值全部来自构图：电荷图、算子和边界与 §2 相同，§2 已经对上。
- 差异集中在介电界面节点（界面 RMS 比全场 RMS 大 10–30 倍）。原因是两边面介电的定义不同：JAXPBSA 先在节点上构造形态学 SES，再在面上取调和平均；APBS `srfm mol` 直接在面点上判定（设计稿 §APBS 兼容范围“介电与离子图”）。
- 自主构图模式下，“APBS 势在 JAX 算子下的残差”用的是 JAX 自己的图，只说明两边算子不同，不作误差指标。
- Born 参照：ion 算例解析溶剂化能 q²·l_B,vac·(1/78.54 − 1)/(2r) = −138.4 kT（l_B,vac = 560.74 Å，r = 2 Å）。上表是单态总能（含离散自能，且 bcfl zero 盒子有限），与 Born 的量不同，不直接比较。

## 4. 待用户决定

1. ~~固定场对拍的数值容差~~ 已定：用户 2026-12-02 定（原话："可"）：固定离散场对拍容差为剥离源项常数比后 全场最大差/峰值 ≤ 1e-5、APBS 势在 JAX 算子下的相对残差 ≤ 1e-5；依据 APBS etol 1e-6，实测场误差 4e-7–6e-7、残差 5e-7–1.3e-6；只用于固定离散场，不用于自主构图。
2. ~~`KT_TO_KCAL` 对应 298.00 K（§1）：保留现状还是另议~~ 已定：用户 2026-12-02 原话："先保持现状"——`KT_TO_KCAL` 不改。对拍报告继续用 `scaled_by_source_ratio` 剥离这 5.0e-4。
3. 批次 2 是否实现与 APBS 兼容的 `srfm mol` 面介电模型（计划 Phase 3 Task 3.2）。

## 5. APBS 一致的 `srfm mol` 构图（`<case>_apbsmol`，Phase 3 Task 3.2，2026-12-02）

`jaxpbsa/apbs/surface_mol.py` 逐步复现 APBS 的 `srfm mol`：参考球 SAS 点 → 原子按 (r + srad) 膨胀的球内设为溶质介电 → 可及 SAS 点 srad 内的面点设回溶剂介电。JAX 用这套图求解，再与 APBS 3.4.1 比较。细化计划：`docs/superpowers/plans/2026-12-02-jaxpbsa-2-0-srfm-mol.md`。

| 量 | ion | dipole | s4lig |
|---|---|---|---|
| 逐面比较（APBS 布局，含最外层）：面数 / 不同 | 823,875 / 0 | 823,875 / 0 | 2,738,019 / 0 |
| 缩放后：全场最大差 / 峰值 | 4.0e-7 | 3.8e-7 | 6.1e-7 |
| 缩放后：APBS 势在 JAX 算子下的相对残差 | 8.9e-7 | 5.4e-7 | 1.26e-6 |
| 缩放后：单态能差（kT） | −8.3e-4 | −2.5e-4 | −7.6e-3 |

- 三个算例的面介电与 APBS **逐面相同**，场误差回到固定离散场（§2）的水平，在用户定的 1e-5 容差内。
- 参考球点数 1936 / 1740 / 1558 与 3.4.1 日志一致（`tests/test_apbs_surface_mol.py`）。
- 按用户 2026-12-02 决定（原话"慢慢来 做"，同意细化计划的 Task D），APBS 输入路径里的 `srfm mol` 已改用这套图。`mg-dummy` 和 `write diel*` 改为写 APBS 布局的全 n 层。JAXPBSA 自己的 binary SES 仍是 MM/PBSA 默认，未改。
- 未检验：零半径原子（本次三个算例里没有）；有盐时的离子可及图 `ion_access_apbs` 只有单测，还没与 APBS `write kappa` 对拍（留给 3.4）。

## 6. `srfm smol`（`<case>_apbssmol`，Phase 3 Task 3.3，2026-12-02）

`smol_smooth` 复现快照 `vpmg.c` `fillcoCoefMolDielSmooth`：在 §5 的 `mol` 面介电上做 Bruccoleri 九点调和平均。与照 C 代码逐行写成的参考循环逐位相等（`tests/test_apbs_surface_mol.py`）。

| 量 | ion | dipole | s4lig |
|---|---|---|---|
| 面介电最大相对差（APBS DX 为 6 位有效数字） | 3.2e-7 | 3.2e-7 | 3.2e-7 |
| 缩放后：全场最大差 / 峰值 | 5.5e-7 | 5.9e-7 | 4.9e-7 |
| 缩放后：APBS 势在 JAX 算子下的相对残差 | 9.5e-7 | 6.9e-7 | 1.25e-6 |
| 缩放后：单态能差（kT） | −8.5e-4 | −2.6e-4 | −7.7e-3 |

在 1e-5 容差内。APBS 输入的 `srfm smol` 已接通（`apbs/run.py`）。

## 7. 线性盐（`<case>_apbsmol_salt0.15`，Phase 3 Task 3.4，2026-12-02）

一对 ±1 离子，各 0.15 M，半径 2.0 Å（I = 0.15 M）。APBS 的 κ̄² = zkappa2 × 离子可及度（`vpmg.c:450-466`），zkappa2 = ε_w·κ²；可及度在 r + 离子半径的膨胀 vdW 球内为 0（`fillcoCoefMolIon`）。细化计划：`docs/superpowers/plans/2026-12-02-jaxpbsa-2-0-salt.md`。

有盐时 κ̄² 和源项带同一套单位常数，势不再等比缩放，§1 的剥离方法不适用。判定离散误差的做法改为：用 APBS 常数再解一次（源项 ÷ 1.0004977，κ̄² = APBS 日志里的 zkappa2 × APBS 可及度），再与 APBS 比较。

| 量 | ion | dipole | s4lig |
|---|---|---|---|
| 面介电逐面：面数 / 不同 | 823,875 / 0 | 823,875 / 0 | 2,738,019 / 0 |
| 离子可及度逐点：节点数 / 不同 | 274,625 / 0 | 274,625 / 0 | 912,673 / 0 |
| zkappa2（JAX / APBS） | 1.273048 / 1.27239 | 同 | 同 |
| APBS 常数重解：全场最大差 / 峰值 | 5.9e-7 | 7.4e-7 | 5.8e-7 |
| APBS 常数重解：APBS 势相对残差 | 8.7e-7 | 8.8e-7 | 9.4e-7 |
| APBS 常数重解：单态能差（kT） | −8.3e-4 | −2.5e-4 | −7.6e-3 |

- 在用户定的 1e-5 容差内。
- zkappa2 之比 1.000517，比源项常数比 1.0004977 多 1.9e-5。APBS 日志的 zkappa2 只有 6 位有效数字（舍入 ≤ 4e-6），其余差额的来源【未核实】，可能是 APBS 计算 κ² 时用的常数与 zmagic 不同。
- 第一轮有两处不一致，都已修正：
  - s4lig 有 235 个面不同：对拍脚本没把离子半径传给 `mol_faces_apbs`。参考球点数取决于 max(srad, 离子半径)；`run.py` 一直是对的。
  - ion 有 2 个可及度节点不同：这两个节点恰在球面上（绝对坐标下 d² − 16 = 7e-15）。`surface_mol` 改用 APBS 的网格坐标系算式 (x − xmin − h·i)²，求和顺序与 C 代码一致，并加了取等测试。改动后重跑 §5、§6 的 6 个无盐算例，结果不变。

## 8. 远场边界 `bcfl sdh` / `bcfl mdh`（`<case>_apbsmol[_salt0.15]_{sdh,mdh}`，Phase 3 Task 3.5，2026-12-02）

新模块 `jaxpbsa/pb/boundary.py`：`sdh_boundary_values` 照搬快照 `vpmg.c` 的 `bcfl_sdh` + `multipolebc`（坐标范围中点为心，单极、偶极、无迹四极，各阶乘球腔解析因子）；`mdh_boundary_values` 照搬 `bcflnew`（逐原子 Debye–Hückel 求和）。现有 `operator.dh_boundary_values`（只用净电荷，MM/PBSA 路径在用）未改（用户 2026-12-02 原话："是的 现有的 不动"）。新增算例 `quad`：净电荷 0、偶极 0、四极非零。

“壳层差”：用 APBS 常数（`apbs_lb()`，以及有盐时取自 APBS 日志的 κ）计算的壳层值，与 APBS `pot.dx` 壳层的最大差除以壳层峰值。全场一栏：无盐取 §1 的剥离，有盐取 §7 的 APBS 常数重解。

| 算例 | 壳层差 | 面介电不同 | 全场最大差 / 峰值 | APBS 势残差 | 单态能差（kT） |
|---|---|---|---|---|---|
| ion sdh | 1.1e-7 | 0 | 2.3e-7 | 1.5e-6 | −3.0e-4 |
| ion mdh | 1.1e-7 | 0 | 2.3e-7 | 1.5e-6 | −3.0e-4 |
| dipole sdh | 1.0e-7 | 0 | 2.3e-7 | 6.8e-7 | −1.8e-4 |
| dipole mdh | 1.5e-7 | 0 | 6.5e-7 | 8.2e-7 | −2.5e-4 |
| quad sdh | 6.9e-8 | 0 | 5.3e-7 | 5.5e-7 | −5.1e-4 |
| quad mdh | 1.1e-7 | 0 | 5.5e-7 | 5.6e-7 | −5.1e-4 |
| s4lig sdh | 3.2e-7 | 0 | 7.6e-7 | 3.5e-6 | −6.1e-3 |
| s4lig mdh | 3.3e-7 | 0 | 7.6e-7 | 3.5e-6 | −6.1e-3 |
| dipole sdh 0.15 M | 2.8e-6 | 0 | 3.4e-7 | 5.6e-7 | −2.5e-4 |
| dipole mdh 0.15 M | 2.8e-6 | 0 | 4.2e-7 | 6.3e-7 | −2.5e-4 |
| s4lig sdh 0.15 M | 2.6e-6 | 0 | 4.8e-7 | 9.7e-7 | −7.6e-3 |
| s4lig mdh 0.15 M | 3.5e-6 | 0 | 6.2e-7 | 9.8e-7 | −7.6e-3 |

- 全部在用户定的 1e-5 容差内。有盐时壳层差（约 3e-6）大于无盐，与 κ 取自 APBS 日志 zkappa2（6 位有效数字）的舍入同量级。
- `quad` 的 `sdh` 壳层差 6.9e-8：四极项与 APBS 一致。现有 `dh_boundary_values` 只用净电荷，在这个算例上给出全零边界（设计稿 §APBS 兼容范围“远场边界”指出的差异）。
- APBS 内部的两个 Bjerrum 长度不一致：边界用的 e²/(4πε₀kT)·1e10（SI 常数）= 560.46 Å，与源项 zmagic/4π 之比 0.9999885（差 1.15e-5）。这可能也是 §7 zkappa2 比值多出 1.9e-5 的来源【未核实】。对拍时边界用 APBS 的 SI 常数，源项用 APBS 日志的 zmagic，分别对应 APBS 的实际做法。

## 9. `mg-auto` focusing（`<case>_mgauto`，Phase 3 Task 3.6，2026-12-02）

`pb/focus.py` 复现 `NOsh_setupCalcMGAUTO` 的层数、间距和中间层平移，以及 `focusFillBound` 的三线性壳层插值。能量按 `extEnergy` 的原子分区递推：当前盒内原子改用当前层势，盒外原子保留上一层贡献；线性总能取该 qf 能量的一半。第一层用 `bcfl zero`（APBS 拒绝把第一层设为 `bcfl focus`），之后各层用粗势插值。

对拍条件：ion/dipole 为 65³，s4lig 为 97³；`cglen=64`、`fglen=24`，细盒中心相对粗盒中心沿 x 平移 1.5 Å；无盐、`lpbe`、`spl0`、`srfm mol`。能量比较使用 APBS 日志最后一个 `Total electrostatic energy`（focusing 每层都会打印，不能取第一层）。

| 算例 | 层数 | 各层间距（JAX / APBS 日志） | 各层中心最大差（Å） | 剥离常数比后全场最大差/峰值 | 能量差（kT，JAX−APBS） |
|---|---|---|---|---|---|
| ion | 2 | 1/1，0.375/0.375 | 1.0e-15 | 4.25e-7 | −9.27e-4 |
| dipole | 2 | 1/1，0.375/0.375 | 8.6e-16 | 3.34e-7 | −4.18e-4 |
| s4lig | 2 | 0.6666666667/0.667，0.25/0.25 | 4.0e-4 | 7.47e-7 | −1.44e-2 |

- s4lig 的间距与中心差来自 APBS 日志只打印 3 位小数；物理长度均为 64/24，最细层 DX 网格与 JAX 完全一致。
- 三层与平移规则另由 `ion_mgauto_probe/apbs.log` 锁定：`cglen=64`、`fglen=8`、细中心 x=24 时，中间层从 24 平移到 20.68629150101524，间距 1/0.3535533905932738/0.125。
- 三个算例场均在上限 1e-5 内；相关测试 `test_pb_focus.py`、`test_apbs_input.py`、`test_apbs_compare.py` 共 34 passed（181 CPU）。

### 9.1 审查修复后复跑（2026-12-02，用户原话："全修"）

修复：`mg-auto` 收敛改为所有层都收敛；`focus_levels` 平移照 `nosh.c` 在下端平移后重查上端；focusing 能量改用照 `Vpmg_qfEnergyPoint` 的取值（恰在盒面上的原子取边界节点值）；`mg-auto` 不等间距列入未支持；对拍脚本 JAX 输出写到 `<case>_mgauto*/jax/`，不再覆盖 APBS 的 DX，并补上 APBS 势残差。

JAX 侧改用 APBS 常数求解（`run_input(..., constants="apbs")`，常数见 `jaxpbsa/apbs/constants.py`），势与能量直接与 APBS 比较，不再按日志 zmagic 缩放。cglen 64、fglen 24，两层。

| 算例 | 第一层 bcfl | 盐 | 全场最大差 / 峰值 | APBS 势相对残差 | 能量差（kT） | APBS 能量（kT） |
|---|---|---|---|---|---|---|
| ion | zero | 0 | 1.3e-7 | 1.2e-6 | 2.5e-4 | 2231.75 |
| ion | sdh | 0 | 3.9e-7 | 2.2e-6 | 7.9e-4 | 2231.85 |
| dipole | zero | 0 | 2.3e-7 | 4.9e-7 | 2.8e-5 | 844.85 |
| dipole | sdh | 0 | 1.5e-7 | 4.9e-7 | 2.8e-5 | 844.85 |
| dipole | sdh | 0.15 M | 2.1e-7 | 4.6e-7 | 2.7e-5 | 844.84 |
| s4lig | zero | 0 | 3.4e-7 | 2.0e-6 | 7.6e-4 | 28844.99 |
| s4lig | sdh | 0 | 8.6e-7 | 2.2e-6 | 9.0e-4 | 28846.59 |
| s4lig | sdh | 0.15 M | 2.1e-7 | 1.1e-6 | 2.7e-4 | 28843.56 |

- 8 个算例都在 1e-5 容差内，各层都收敛；层网格差与 §9 相同（s4lig 日志 3 位小数）。
- s4lig 能量差从 §9 的 −0.0145 kT 降到 7.6e-4 kT：§9 用日志里舍入过的 zmagic（7042.98，相对误差 5.3e-7）缩放，乘上 28845 kT 约 0.015 kT；现在用 cgs 常数精确值（7042.98371）。
- 旧版脚本留下的 `ion/dipole/s4lig_mgauto/pot_apbs.dx` 与 APBS 的 `pot.dx` 内容相同，未删除。

## 10. `chgm spl2` / `spl4`（`<case>_apbsmol_{spl2,spl4}`，Phase 3 Task 3.7，2026-12-02）

`charges.assign_density_bspline` 按快照 `bspline2`/`bspline4` 实现分段二次/四次权重；现有 spl0 三线性分配不变。边界行为与 APBS 一致：原子可在盒外 1 格（spl2）或 2 格（spl4）内被接受，但目标节点越界时丢弃该节点贡献。`spl2` 能量使用 `½Σρu·h³`，`spl4` 仍使用原子三线性插值的点能量；`usemap charge` 同样走体积能量。

对拍条件：ion/dipole 65³、s4lig 97³，h=0.5，无盐，`lpbe`、`bcfl zero`、`srfm mol`。电荷图差含 APBS DX 6 位有效数字舍入。

| 方法 | 算例 | 电荷图最大差（e/Å³） | 缩放后场最大差/峰值 | APBS 势相对残差 | 能量差（kT，JAX−APBS） |
|---|---|---|---|---|---|
| spl2 | ion | 0 | 7.21e-7 | 1.88e-6 | −2.90e-4 |
| spl2 | dipole | 3.0e-15 | 4.99e-7 | 8.99e-7 | −1.20e-4 |
| spl2 | s4lig | 4.85e-7 | 7.40e-7 | 1.62e-6 | −5.01e-3 |
| spl4 | ion | 3.84e-7 | 2.85e-7 | 2.96e-6 | −3.01e-4 |
| spl4 | dipole | 4.65e-8 | 5.07e-7 | 1.26e-6 | −1.15e-4 |
| spl4 | s4lig | 4.89e-7 | 4.34e-7 | 2.28e-6 | −4.27e-3 |

- 六个算例场均在上限 1e-5 内；电荷图差与 DX 精度同量级。
- C 参考循环逐位相等、随机位置电荷守恒（1e-12）、边界丢节点和体积能量单测共 8 passed；APBS 输入/执行测试 31 passed。
- `mg-auto + spl2` 的分区体积能量尚未实现，输入检查明确列出；`mg-auto + spl4` 可走现有点能量分区。

## 11. `write atompot`、`calcenergy comps` 与 `PRINT`（`<case>_energy`，Phase 3 Task 3.8，2026-12-02）

脚本 `scripts/apbs_energy_compare.py` 为 ion/dipole/s4lig 各写两个 ELEC 块（`sdie=78.54` 与 `1.0`），使用 `calcenergy comps`、`write atompot flat` 和 `print elecEnergy solv - ref end`。APBS 与 JAX 都用 `etol/tol=1e-10`（JAX 1e-11）、APBS 常数、fp64。APBS 日志的 kJ/mol 用 `vunit.h` 的 SI 常数换算：2.4789716973924802 kJ/mol/kT；这与源项使用的 cgs 常数不是同一套。

| 算例 | 网格 | 溶剂化能 JAX / APBS（kT） | 差（kT） | atompot 文件最大差 | 逐原子能量最大差（kT） |
|---|---|---|---|---|---|
| ion | 65³ | −129.7646631584 / −129.7646631596 | 1.24e-9 | 0 | 1.77e-9 |
| dipole | 65³ | −33.0248658050 / −33.0248658060 | 9.92e-10 | 0 | 5.66e-10 |
| s4lig | 97³ | −824.7853974214 / −824.7853974302 | 8.77e-9 | 0 | 7.17e-9 |

- `sample_grid` 按 `Vgrid_value` 的八项次序、`floor/ceil` 和距边界 <1e-4 Å 的索引吸附实现；`Vpmg_qfAtomEnergy` 使用不吸附的 `snap=False` 分支。格点、亚格点、边界与越界的标量 C 参考逐位相等。
- 三个算例的 `atompot` 文本按 APBS 的 `%12.6e` 精度逐值一致；总能量与逐原子能量差在 1e-8 kT 量级。
- `calcenergy comps` 的 fixed/mobile/dielectric 与 APBS 日志同口径。APBS 的 fixed/dielectric 只打印 `%g`（6 位有效数字），因此 s4lig 的分量日志换算差为 0.01016 kT；总能量和逐原子日志使用 12 位有效数字，差为 7e-9 kT。没有把日志舍入差当成求解误差。
- `PRINT elecEnergy` 与旧写法 `energy` 均支持按名称或 1-based 编号做加减；结果同时给 kT 与 kJ/mol。`elecForce` 只识别并明确列为未支持。
- `mg-auto + calcenergy comps` 的分区场能量尚未实现，输入检查明确拒绝；`mg-auto + write atompot` 可取最细层势。

### 11.1 ion 溶剂化能网格加密（只记录，不设门槛）

同一 h=0.5 对拍口径，固定 32 Å 物理盒长，`sdie=78.54−1.0`，APBS 常数：

| h（Å） | 网格 | 溶剂化能（kT） | 相对 Born −138.4 kT |
|---|---|---|---|
| 1.0 | 33³ | −126.013906 | +12.386094 |
| 0.5 | 65³ | −129.764663 | +8.635337 |
| 0.25 | 129³ | −124.975656 | +13.424344 |

三次都收敛，但**没有观察到单调趋近 Born 值**；按计划只记录，不设通过门槛，也不把该非单调结果解释为已经收敛。证据：`ion_born_convergence/report.json`。

### 11.2 有盐时的 mobile 能量（2026-12-03 验收修复，用户 2026-12-03 原话："你先修好了 然后告诉我们接下来干嘛"）

验收发现 `run.py` 把 `calcenergy comps` 的 mobile 能量写死为 0；APBS 线性 PB 有盐时 mobile = ½·Σ zkappa2·κ·u²·h³/zmagic（`vpmg.c` `Vpmg_qmEnergyNONLIN` 线性分支），不为零。§11 三个算例都无盐，所以没暴露。修复：新增 `observables.mobile_energy_kT`，`_component_outputs` 传入当前问题的 κ̄²。

APBS 3.4.1 核对（0.15 M、`bcfl sdh`、65³、APBS 常数，`experiments/2026-12-03_jaxpbsa2_accept/mobile_salt/`）：

| 算例 | mobile JAX / APBS（kT） | 总能量差（kT） |
|---|---|---|
| ion | 0.0967367 / 0.0967369 | 6.9e-9 |
| dipole | 0.00427692 / 0.00427693 | 4.4e-9 |

mobile 的差在 APBS 日志 `%g`（6 位有效数字）舍入以内；fixed/dielectric 约 1e-3 kT 的差同样是 6 位有效数字舍入（1634 kT 上为 6e-7）。


## 12. `srfm spl2` / `spl4`（`<case>_apbsspl{2,4}[_salt0.15]`，Phase 4.4，2026-12-03）

计划：`docs/superpowers/plans/2026-12-03-jaxpbsa-2-0-srfm-spline.md`。新增 APBS `srfm spl2`/`spl4`：主机端 `apbs/surface_spline.py` 逐行复现 `vpmg.c` `fillcoCoefSpline`/`fillcoCoefSpline4`（逐原子连乘、VPMGSMALL 跳过、盒外/零半径原子忽略、spl4 各数组幂次取法照搬），APBS 输入路径放开 `srfm spl2/spl4`（缺 `swin` 报错，`spl3` 仍未支持）；可微版本 `pb/surface_spline.py`（log 空间连乘，内核精确为 0），`make_force_solver(..., srfm=, swin=)` 接入坐标力。

运行：`python scripts/apbs_compare.py <case> --mode apbsspl2|apbsspl4 [--salt 0.15]`（181 CPU，APBS 3.4.1，swin 0.3，pdie 1 / sdie 78.54，零边界，spl0 电荷）。判据沿用：面图到 DX 输出精度（APBS `%12.6e`，半 ulp 5e-7）；剥离源项常数比（有盐用 APBS 常数重解）后场最大差/峰值 ≤ 1e-5、APBS 势相对残差 ≤ 1e-5。

| 算例 | 过渡面数 | 面介电最大相对差 | 场差/峰值 | APBS 势相对残差 | 能量差 (kT) | APBS 能量 (kT) |
|---|---:|---:|---:|---:|---:|---:|
| ion spl2 | 684 | 2.15e-7 | 4.45e-7 | 8.83e-7 | −8.10e-4 | 1618.6326 |
| dipole spl2 | 834 | 3.81e-7 | 5.38e-7 | 7.30e-7 | −2.48e-4 | 502.4757 |
| s4lig spl2 | 20400 | 4.93e-7 | 4.73e-7 | 1.23e-6 | −7.62e-3 | 14626.9204 |
| dipole spl2 0.15 M | 834 | 3.81e-7 | 6.06e-7 | 6.56e-7 | −2.48e-4 | 502.4713 |
| ion spl4 | 684 | 3.96e-7 | 4.10e-7 | 8.08e-7 | −8.44e-4 | 1622.7817 |
| dipole spl4 | 834 | 4.83e-7 | 5.55e-7 | 7.11e-7 | −2.54e-4 | 506.4233 |
| s4lig spl4 | 20382 | 4.99e-7 | 6.61e-7 | 1.24e-6 | −7.56e-3 | 14679.9109 |
| dipole spl4 0.15 M | 834 | 4.83e-7 | 7.50e-7 | 8.34e-7 | −2.54e-4 | 506.4189 |

有盐时离子可及度与 APBS `kappa.dx` 最大绝对差 4.9e-8（spl2）/ 4.9e-8（spl4），在 DX 精度内。8 例全部在容差内；s4lig 能量差与 §5 `srfm mol` 下同量级。证据：各目录 `report.json`、`apbs.log`；运行日志 `experiments/2026-12-03_jaxpbsa2_srfm_spline/compare_run.log`。

可微版本（Task B）：与主机复现在舍入界内一致（spl2 64ε；spl4 64ε·Σ|c_k|e^k，因单项式基求值有抵消，实测 p(e)−1 = 3.8e-10）；ion/dipole × 表面 spl2/spl4 × 电荷 spl2/spl4 的坐标力与 fp64 中心差分一致（rtol 2e-5、atol 2e-6）。spl4 表面的差分步长按 δ 扫描取 1e-4：δ = 1e-3/1e-4/1e-5/1e-6/1e-7 时 (0,0) 分量差 −1.9e-5/−3.9e-7/+2.7e-5/−3.6e-4/+6.1e-3（舍入噪声被 1/δ 放大）；spl2 在 1e-5–1e-6 处差 ≤ 6e-9。


## 13. `calcforce comps` 与 `PRINT elecForce`（`<case>_force_<srfm>_<chgm>[_salt0.15]`，Phase 4.4，2026-12-04）

计划：`docs/superpowers/plans/2026-12-03-jaxpbsa-2-0-calcforce.md`。APBS `calcforce comps/total` 与 `PRINT elecForce`：`apbs/forces_ref.py` 照抄 `qfForceSpline2/4`、`Vpmg_dbForce`、`Vpmg_ibForce`（LPBE）与 `Vacc_splineAccGradAtomNorm/4`；`make_force_solver(components=True)` 把 JAX 坐标力拆为 qf/db/ib/bc（分别只经电荷图、面介电、κ̄²、壳层），`constants="apbs"` 供对拍；APBS 输入放开 mg-manual + chgm spl2/spl4 的 calcforce，`run_input` 按 APBS 公式输出逐原子/净力，`PRINT elecForce` 按块加减。

**C1（同一个 JAX 收敛解上，APBS 公式 vs JAX 分量，dipole 33³ h 0.5，0.15 M，APBS 常数）**：表面 spl2 下 qf/db/ib 相对峰值差 2.3e-12 / 1.0e-13 / 1.1e-11；表面 spl4 下 db 8.1e-8、ib 4.4e-6——来源是七次多项式单项式求值的抵消（R+irad = 3.8 Å 时 ε·Σ|c_k|e^k = 3.0e-7，fp64 值与导数对 40 位精确值最大差 1.5e-7；R = 1.8 Å 时 2.3e-9），两边各带这一噪声，再经归一化梯度 1/χ 放大。测试判据取实测 ×10：spl2 1e-10、spl4 5e-5。

**C2（APBS 3.4.1，`print elecForce solv - ref end` 的逐原子 12 位输出，单位 kT/Å）**：`python scripts/apbs_compare.py <case> --force SRFM CHGM [--salt 0.15]`；溶剂块 sdie 78.54、参考块 sdie 1、两块 `bcfl zero`、swin 0.3、srad 1.4；JAX 用 APBS 常数、tol 1e-10。

| 算例 | qf | db | ib | 总力 | 总力峰值 (kT/Å) |
|---|---:|---:|---:|---:|---:|
| dipole spl2/spl2 | 2.0e-7 | 7.2e-7 | — | 2.2e-7 | 22.9 |
| dipole spl2/spl4 | 1.8e-7 | 8.5e-7 | — | 2.0e-7 | 22.8 |
| dipole spl4/spl2 | 1.3e-7 | 5.1e-7 | — | 1.4e-7 | 23.1 |
| dipole spl4/spl4 | 1.2e-7 | 5.5e-7 | — | 1.4e-7 | 23.0 |
| dipole spl2/spl2 0.15 M | 2.0e-7 | 7.2e-7 | 2.0e-7 | 2.2e-7 | 22.9 |
| dipole spl2/spl4 0.15 M | 1.8e-7 | 8.5e-7 | 1.8e-7 | 2.0e-7 | 22.8 |
| dipole spl4/spl2 0.15 M | 1.3e-7 | 5.1e-7 | 6.5e-8 | 1.4e-7 | 23.1 |
| dipole spl4/spl4 0.15 M | 1.2e-7 | 5.5e-7 | 5.5e-8 | 1.4e-7 | 23.0 |
| s4lig spl2/spl2 | 2.2e-6 | 1.5e-7 | — | 2.1e-6 | 60.7 |
| s4lig spl2/spl4 | 1.6e-6 | 1.4e-7 | — | 1.6e-6 | 60.0 |
| s4lig spl4/spl2 | 2.4e-6 | 3.0e-7 | — | 2.3e-6 | 59.7 |
| s4lig spl4/spl4 | 1.8e-6 | 2.8e-7 | — | 1.8e-6 | 59.2 |

表中为各分量最大差 / 该分量 APBS 峰值（列名“表面/电荷”）。ion 的溶剂化力本身是零附近的噪声（APBS 净力 5e-7–1e-6 kT/Å，JAX spl2 表面 ~1e-13、spl4 表面 ~5e-8），相对差无意义，记绝对差：总力 ≤ 9.2e-7 kT/Å。全部 16 例 JAX 收敛。判据：沿用用户 2026-12-02 同意的场容差口径，分量最大差/峰值 ≤ 1e-5（ion 用绝对差，≤ APBS 自身净力噪声量级）；16 例全部满足。

s4lig 分子净力约 (−63, 22, −22) kT/Å（spl2/spl2），APBS 与 JAX 一致：两块都是 `bcfl zero`（接地盒），配体电荷分布不对称时盒壁的像电荷作用不抵消，不是连续极限下的物理溶剂化净力。

输入路径（`run_input`，主机构图 + APBS 公式）与 JAX 自动微分分量：dipole qf 5.5e-12、db 3.3e-13（相对峰值）。运行日志 `experiments/2026-12-03_jaxpbsa2_srfm_spline/force_run.log`。


## 14. `npbe` 与一般离子组成（`<case>_npbe_<srfm>_<ions>[_q3]`，Phase 4.4，2026-12-04）

计划：`docs/superpowers/plans/2026-12-04-jaxpbsa-2-0-npbe.md`。APBS `npbe` 与一般离子组成：新模块 `pb/nonlinear_ions.py`（离子项 f(u)=Σ_j(−s_j q_j)e^{−q_j u}，s_j=c_j/2I，|q u|>30 一阶延拓保持凸；Newton 结构同现有 1:1，另加“全步残差减半即接受”）；能量按 APBS `Vpmg_energy`（有盐 qf − diel − qm，零盐 ½qf）；APBS 输入放开 mg-manual 的 `npbe`（mg-auto、calcforce、calcenergy comps 仍列出）；现有 `nonlinear.py` 未改。

运行：`python scripts/apbs_compare.py <case> --npbe SRFM [--ions z:c:r,...] [--qscale k]`（181 CPU，APBS 3.4.1，`bcfl zero`，chgm spl0，`run_input(..., constants="apbs", tol=1e-10)`）。“APBS 势相对残差”= APBS 写出的势在本方**非线性**算子（精确指数）下的真残差 / ‖b‖。

| 算例（表面 / 离子） | 场差/峰值 | APBS 势相对残差 | APBS 总能 (kT) | 总能差 (kT) | qm (kT) | qm 差 | 离子区 max\|q u\| | Newton 步 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dipole mol 1:1 0.15 M | 2.5e-7 | 5.7e-7 | 514.7082 | −1.5e-11 | 3.9493e-3 | −4.7e-10 | 0.45 | 2 |
| dipole mol 2:1 (Mg²⁺ 0.05 + Cl⁻ 0.1) | 2.7e-7 | 4.5e-7 | 514.7081 | 1.1e-10 | 3.9640e-3 | −4.9e-10 | 0.90 | 2 |
| dipole spl2 1:1 | 1.2e-7 | 3.4e-7 | 502.4713 | −7.0e-11 | 3.7993e-3 | −6.7e-11 | 0.53 | 2 |
| dipole spl2 2:1 | 4.2e-7 | 5.9e-7 | 502.4713 | −1.3e-10 | 3.8131e-3 | −9.0e-11 | 1.07 | 2 |
| ion ×3 mol 1:1 | 6.3e-8 | 5.0e-7 | 14712.8908 | 2.7e-10 | 7.6316e-1 | 6.9e-10 | 3.16 | 4 |
| ion ×3 mol 2:1 | 2.3e-8 | 4.9e-7 | 14713.1051 | −1.9e-10 | 7.0303e-1 | 1.8e-10 | 6.68 | 3 |
| s4lig mol 1:1 | 1.9e-7 | 7.7e-7 | 14915.5479 | −3.5e-10 | 7.1365e-1 | −5.2e-8 | 2.75 | 3 |
| dipole mol 零盐 | 1.8e-7 | 4.3e-7 | 514.7127 | 2.2e-5 | — | — | — | 0 |

8 例全部在判据内（场 ≤ 1e-5、残差 ≤ 1e-5）。有盐时总能差 ≤ 3.5e-10 kT，远小于分量差（qf、diel 各约 4e-5 kT）：npbe 能量泛函在解处驻定，势误差只以二阶进入总能。零盐 npbe 退回 ½qf，能量差 2.2e-5 kT（相对 4e-8），与 lpbe 对拍同量级。离子区 max|q u| ≤ 6.7，没有触发 |q u|>30 的延拓段，也远离 APBS 的 ±85 截断。

**Newton 停滞的修复**：ion ×3、1:1 首轮在 60 步时报未收敛（真残差停在 1.66e-10·‖b‖，tol 1e-10），场与 APBS 已一致到 6e-8。诊断：最大残差在离子区边上（2.8e-5，远大于该处舍入），能量 Armijo 判据在近收敛时被大自能的舍入支配，全步被拒、只走噪声级小步。改为每步先试全 Newton 步、残差范数减半即接受，否则走能量回溯：该例 4 步收敛到 3.2e-13·‖b‖，2:1 不变（3 步 1.3e-11）。表中 ion ×3 1:1 为修复后重跑；其余 7 例在修复前跑出（都在 2–3 步内由能量线搜索接受全步收敛，修复不改变其收敛解）。现有 `nonlinear.npb_newton`（1:1）用同一能量线搜索，按“现有的不动”未改。运行日志 `experiments/2026-12-04_jaxpbsa2_npbe/npbe_run.log`。


## 15. 派生场与可及度图（`<case>_derived_<lpbe|npbe>[_salt0.15]`，Phase 4.4，2026-12-04）

计划：`docs/superpowers/plans/2026-12-04-jaxpbsa-2-0-derived-fields.md`。APBS `write lap/edens/ndens/qdens/smol/sspl/vdw/ivdw`：新模块 `apbs/derived.py` 照 `Vpmg_fillArray`、`Vgrid_curvature/gradient`、`Vacc_vdwAcc/ivdwAcc/molAcc/splineAccAtom`；按源码，`lap` = (u_xx+u_yy+u_zz)/3，`edens` = ε·|∇u|²（ε 由 molAcc 给出，附录 §4 写的 −∇·ε∇φ 与源码不符），`ndens/qdens` 只在 ivdw 可及节点、lpbe 用二阶展开、npbe 用指数（M）；mg-manual 放开（mg-dummy 不能写需要电势的四种，mg-auto 未放开）。

运行：`python scripts/apbs_compare.py <case> --derived lpbe|npbe [--salt 0.15]`（181 CPU，APBS 3.4.1，`srfm mol`，`bcfl zero`，swin 0.3，srad 1.4；JAX 为 `run_input(..., constants="apbs", tol=1e-10)`）。表中为最大差/APBS 峰值；“固定电势检验”把 APBS 写出的 pot.dx 代入本方公式，再与 APBS 写出的派生场比，隔离公式差与势差（pot.dx 只有 7 位有效数字，二阶差分放大，lap 一项因此高于直接对比）。

| 算例 | lap | edens | ndens | qdens | sspl | smol/vdw/ivdw 不同点数 | 固定电势检验 lap/edens/ndens/qdens |
|---|---:|---:|---:|---:|---:|---|---|
| dipole lpbe 零盐 | 2.0e-8 | 1.2e-7 | — | — | 4.8e-8 | 0/0/0（274,625 点） | 2.5e-7 / 3.3e-7 / — / — |
| dipole lpbe 0.15 M | 2.0e-8 | 3.1e-7 | 1.7e-7 | 4.9e-7 | 4.8e-8 | 0/0/0 | 3.7e-7 / 7.3e-7 / 1.6e-7 / 4.5e-7 |
| dipole npbe 0.15 M | 2.0e-8 | 3.3e-7 | 1.6e-7 | 4.8e-7 | 4.8e-8 | 0/0/0 | 4.9e-7 / 7.3e-7 / 1.6e-7 / 3.7e-7 |
| s4lig lpbe 0.15 M | 1.3e-7 | 3.0e-7 | 7.4e-7 | 9.1e-7 | 5.0e-8 | 0/0/0（912,673 点） | 2.7e-7 / 2.7e-7 / 5.6e-7 / 1.2e-7 |
| s4lig npbe 0.15 M | 1.3e-7 | 3.0e-7 | 8.7e-7 | 7.2e-7 | 5.0e-8 | 0/0/0 | 2.7e-7 / 1.9e-7 / 4.8e-7 / 5.4e-7 |

smol/vdw/ivdw 三张 0/1 图在 5 例上逐点相同（含 s4lig 的 molAcc：几何判据与 APBS `fastMolAcc` 的格子限定在这些算例上没有差别）；sspl 差 ≤ 5.0e-8（DX 精度）；派生场 ≤ 9.1e-7、固定电势检验 ≤ 7.3e-7，全部在场容差口径（1e-5）内。运行日志 `experiments/2026-12-04_jaxpbsa2_derived/derived_run.log`（dipole npbe 0.15 M 为单独首跑）。


## 16. APOLAR 与 `read parm flat`（`<case>_apolar_*`、`alafrag_apolar_wca_*`，Phase 4.4，2026-12-04）

计划：`docs/superpowers/plans/2026-12-04-jaxpbsa-2-0-apolar.md`。APBS `APOLAR` 与 `read parm flat`：新模块 `apbs/apolar.py`（SASA、SAV、WCA 照 `vacc.c`/`routines.c initAPOL/energyAPOL`，Vclist 自动区域、浮点累加取点、WCA 窗口的 int 截断均照搬）与 `formats/vparam.py`（flat 参数文件，按名字覆盖 PQR 的 q/R/ε，ELEC 同样生效）；`PRINT apolEnergy`；APOLAR `calcforce` 与 `PRINT apolForce` 未做（E3）。

运行：`python scripts/apbs_compare.py <case> --apolar GRID GAMMA PRESS`（bconc 0）与 `python scripts/apbs_compare.py alafrag --wca GRID BCONC GAMMA PRESS`（参数文件为快照 `tools/conversion/param/vparam/vparam-amber-parm94.dat`）。γ = 0.0226778 kJ/mol/Å²，p = 0.2394 kJ/mol/Å³，dpos 0.2，sdens 10，srad 1.4。逐原子 SASA、逐原子 WCA、总非极性能都是 APBS 的 12 位输出；总 SASA、SAV 只有 `%g`。

| 算例 | 逐原子 SASA 最大差 (Å²) | 逐原子 WCA 最大差 (kJ/mol) | SAV (JAX / APBS %g) | 总非极性能 (kJ/mol) | 总能差 |
|---|---:|---:|---|---:|---:|
| ion, grid 0.5 | 8.0e-12 | — | 163.75 / 163.75 | 42.49609151283 | 1.7e-12 |
| dipole, grid 0.5 | 3.0e-12 | — | 180.25 / 180.25 | 46.75303682428 | 4.1e-13 |
| s4lig, grid 0.5 | 4.9e-12 | — | 3365.625 / 3365.62 | 844.8890194535 | 3.5e-11 |
| s4lig, grid 0.25 | 4.9e-12 | — | 3362.375 / 3362.38 | 844.1109694535 | 3.5e-11 |
| ALA 片段 + parm94, bconc 0.033428, grid 0.5 | 4.5e-12 | 5.4e-13 | — | 51.32918070373 | 5.8e-12 |
| 同上, grid 0.25 | 4.5e-12 | 6.5e-13 | — | 51.28457177929 | 3.5e-12 |

全部在 APBS 打印精度内（12 位输出的末位舍入）。SAV 的差只来自 `%g` 打印。单球 SAV 相对 4/3·π(R+srad)³ 的误差随网格 0.5 → 0.25 为 0.73% → 0.29%（只记录）。运行日志 `experiments/2026-12-04_jaxpbsa2_apolar/apolar_run.log`。


### 16.1 APOLAR 力（`alafrag_apolar_force_*`，2026-12-04）

APOLAR 力（`calcforce total/comps`、`PRINT apolForce`）：`apolar.apolar_forces` 照 `forceAPOL`——sasa = 原子**自身** SASA 的 dpos 中心差分（`Vacc_atomdSASA`，邻居 SASA 变化不计）、sav = 可及 SAS 点位移和的解析式（`Vacc_atomdSAV`）、wca = WCA 力积分（`Vacc_wcaForceAtom`）；三项都是 APBS 存的**未乘 γ/p 的原始量**，comps 打印的 tot = −(γ·sasa + p·sav + bconc·wca)（wca 已含 ρ 又乘 bconc），`PRINT apolForce` 的 tot = 三项直接相加——这些是 APBS 源码的口径，照搬并标注。

运行：`python scripts/apbs_compare.py alafrag --apolforce 0.5 0.033428 0.0226778 0.2394`（ALA 片段 + parm94，`calcforce comps`，`print apolForce np end`）。逐原子 12 位输出：sasa 最大差 3.0e-12（峰值 25.09）、sav 3.3e-12（33.49）、wca 5.0e-14（0.909）、tot 4.8e-12（54.37），相对峰值 ≤ 1.2e-13，在打印精度内。只跑了这一个算例（7 原子，三项均非零）。
