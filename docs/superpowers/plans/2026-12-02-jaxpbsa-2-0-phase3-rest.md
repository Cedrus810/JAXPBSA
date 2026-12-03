# JAXPBSA 2.0 后续施工计划（Phase 3 Task 3.6–3.10 与 Phase 4）

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans。Steps 用 `- [ ]` 跟踪。

2026-12-02 · 接 `docs/superpowers/plans/2026-12-01-jaxpbsa-2-0.md`（Phase 1–2、3.1–3.5 已完成，见 `docs/JAXPBSA_2_0_STATE.md`）

**Spec：** `docs/JAXPBSA_2_0_DESIGN.md`、`docs/JAXPBSA_2_0_APBS_FEATURES.md`。用户 2026-12-02 原话："写  然后 后续施工计划也写了"。

## 必读

`docs/JAXPBSA_2_0_STATE.md` 的“必读”全部，加本文件。

## 沿用的约束（已由用户确定，不再重复讨论）

- 现有函数与 `PBParams` 默认值不动，新行为走新函数 / 新模块（"是的 现有的 不动"）。
- 对拍容差：固定离散场或复现 APBS 构图时，剥离源项常数比（无盐）或用 APBS 常数重解（有盐、含 APBS 边界）后，场最大差/峰值 ≤ 1e-5，APBS 势相对残差 ≤ 1e-5。
- `KT_TO_KCAL` 保持现状。
- 测试、对拍一次只开一个进程；181 CPU；不跑 git；每个任务完成后写 commit 草稿并更新 STATE、CHANGELOG、RESULTS、ledger。
- 对拍算例：ion、dipole、quad、s4lig（`scripts/apbs_compare.py`）。

## 每个任务的统一完成条件

1. 新函数有单测，先看失败再实现。
2. APBS 可对拍的功能：三个以上算例与 APBS 3.4.1 对拍，在上面的容差内；不在容差内就回到源码找第一处不同（附录 §8 末段的顺序），不调参数去凑。
3. APBS 输入路径接通，`unsupported_phase1` 的支持范围同步放开，旧的“应列为未支持”测试相应改为仍未支持的选项。
4. 文档同一步更新（STATE、对拍 README 新节、CHANGELOG、RESULTS §24、ledger），写 commit 草稿。

---

## Task 3.6：`bcfl focus`、`mg-auto`、`bcfl map`

**APBS 定义（快照源码，执行前再读一遍原文）**
- `generic/nosh.c:1877-2060` `NOsh_setupCalcMGAUTO`：
  - 粗、细间距 `cgrid = cglen/(dime−1)`，`fgrid = fglen/(dime−1)`，各层 `dime` 相同。
  - 层数：若 `fgrid/cgrid < VREDFRAC (0.25)`，则 `tnfocus = ceil(log(fgrid/cgrid)/log 0.25) + 1`，否则为 2；`nfocus` 取三轴最大值。
  - 每层间距比 `redrat = (fgrid/cgrid)^(1/(nfocus−1))`；第 0 层中心 = cgcent，最后一层 = fgcent，中间层先放在 fgcent，掉出上一层就平移回去（两端都掉出、或最细层掉出时报错）。
- `mg/vpmg.c:1984-` `focusFillBound`：细网格壳层上每个点在上一层网格上三线性插值（`ihi = ceil`、`ilo = floor`，各轴截断到 [0, n−1]，`dx = ifloat − ilo`，8 项求和顺序见源码）；点落在上一层外（容差 VSMALL）报错。
- `bcfl map`：`bcfl_map` + `focusFillBound(thee, VNULL)`，从 `usemap pot` 读入的势图插值。
- 能量：focusing 时的能量取法（`extEnergy`、分区）在 `vpmg.c:279`、`:2546-2612`。执行前读完再定实现，并在本文件补一节。

**能量口径（2026-12-02 已从快照核实）**：`Vpmg_qfEnergyPoint` 用 `atom->partID` 分区；`extEnergy` 把上一层中落在当前盒外的原子 `partID` 设为 1，其余设为 0，并将这部分 `qfEnergy` 存入下一层的 `extQfEnergy`。因此第 i 层总能 = 当前盒内原子在当前层势上的 `Σqᵢu(rᵢ)` + 上一层中盒外原子的能量；盒界上的原子归当前层。线性总能再乘 ½。实现为逐层递推，而不是只用最细层重算全部分子。

**文件**
- 新建 `jaxpbsa/pb/focus.py`：
  - `focus_levels(cglen, fglen, ccenter, fcenter, dime) -> list[GridSpec]`：照搬层数、间距、中心与平移规则；出界情形抛 `ValueError`，信息照 APBS。
  - `interpolate_shell(u_coarse, coarse: GridSpec, fine: GridSpec) -> jnp.ndarray[nx,ny,nz]`：照搬 `focusFillBound`，壳层以外为 0；出界抛错。
- `jaxpbsa/apbs/input.py`：`mg-auto` 及 `cglen/fglen/cgcent/fgcent` 从“已识别未实现”改为建模；`bcfl map`、`usemap pot`、`read pot` 放开。
- `jaxpbsa/apbs/run.py`：`mg-auto` 逐层求解，第 0 层用 `bcfl`（zero/sdh/mdh），之后各层用 `interpolate_shell`；写出最细层。
- `scripts/apbs_compare.py`：`--mode apbsmol --auto CGLEN FGLEN`，生成 `mg-auto` 输入，比较最细层势与能量；逐层比较网格（读 APBS 日志里的各层中心与间距）。

**测试（先写）**
1. `focus_levels`：用 APBS 日志实际打印的层数、间距、中心做期望值，至少两组（一组 2 层，一组 ≥ 3 层且需要平移）。期望值从一次 APBS `mg-auto` 运行的 `io.mc` 里抄，抄的来源写进测试注释。
2. `interpolate_shell`：仿射场 u = a·x + b 上精确（三线性对仿射场精确），细网格壳层与解析值差 < 1e-12；细网格出界时报错。
3. `bcfl map` 往返：先用 `mg-manual` 写 pot，再用 `bcfl map` 读回，细网格壳层等于插值结果。

**完成条件**：ion、dipole、s4lig 的 `mg-auto`（例：cglen 64、fglen 24、dime 65）最细层场与能量在容差内；各层网格与 APBS 日志逐项相同。

**审查修复（2026-12-02，"全修"）**：各层收敛判定、平移重查、盒面原子取值、不等间距检查、APBS 常数模式与对拍补残差、补 `sdh`/盐 的 `mg-auto` 对拍，见对拍 README §9.1、ledger。

## Task 3.7：`chgm spl2`、`chgm spl4`

**APBS 定义（2026-12-02 已读快照）**：`vpmg.c:5257-5288` `bspline2`/`dbspline2`（分段二次，每轴 3 点）；`bspline4`/`dbspline4`（`:6921-6985`）与 `VCM_BSPL4` 分支（`:5052-5062`）及 `fillcoPermanentMultipole`（`:7025-7257`）。`VFCHI4(i,f)=2.5+i−f` 明示在 `:6917-6919`；`VFCHI` 不在快照中，按权重中心与对拍确定为 `1.5+i−f`。PQR 点电荷路径的偶极/四极项均为零。边界节点越界时丢弃贡献，不折回边界。`spl2` 时 qf 能量走 `Vpmg_qfEnergyVolume`（`:1741-1756`，体积积分而非逐点插值）；`spl4` 仍走 `Vpmg_qfEnergyPoint`。`mg-auto + spl2` 的分区体积能量尚未实现，输入检查明确列出。

**文件**
- `jaxpbsa/pb/charges.py` 末尾新增 `assign_density_bspline(coords, q, grid, order)`（order 2 / 4），现有 `assign_density`（spl0）不动。
- `jaxpbsa/pb/observables.py` 新增 `state_energy_volume_kT(u, rho, grid)`（½Σρu·h³），供 `spl2` 的 APBS 能量定义。
- `apbs/input.py`、`run.py`：`chgm spl2/spl4` 放开，能量按 APBS 对应定义。

**测试（先写）**
1. 照 C 代码逐行写 `bspline2`/`bspline4` 参考实现，与向量化实现逐位相等。
2. 总电荷守恒（远离边界的随机位置，1e-12）；单位分割（权重和为 1）。
3. `write charge` 对拍：电荷图与 APBS 逐点差 ≤ DX 精度。

**完成条件**：三算例 `spl2`、`spl4` 的电荷图、场、能量在容差内。

## Task 3.8：`write atompot`、能量分量与 `PRINT`（✅ 2026-12-02 完成）

**APBS 定义**：`atompot` 用 `Vgrid_value`（`src/mg/vgrid.c`，执行前读）；`calcenergy comps`（`Vpmg_qfAtomEnergy` 等）；`PRINT elecEnergy` 的加减与旧写法 `energy`（附录 §4）。

**文件**
- `apbs/run.py`：`write atompot`（flat 格式，照 APBS 列格式）；`calcenergy comps` 输出逐原子能。
- `apbs/input.py`：`PRINT elecEnergy/elecForce` 解析与组合；第一批不含 force。
- `apbs/run.py`：多 ELEC 块之间按名称或编号做 `PRINT` 加减，输出单位与 APBS 一致（kJ/mol，按 APBS 常数换算并另给 kT）。

**测试 / 对拍**
1. `Vgrid_value` 参考实现逐位比较（格点上、亚格点、边缘）。
2. 溶剂化能：两 ELEC 块（sdie 78.54 与 1.0）+ `PRINT elecEnergy solv - ref end`，与 APBS 输出对拍（APBS 常数下，能量差 ≤ 1e-5 相对或 ≤ 1e-3 kT，取较宽者，依据：单态能差实测 ≤ 7.6e-3 kT 的 s4lig 在两态相减后大部分抵消；执行时以实测为准，超出则停下报告）。
3. `atompot` 与 APBS 输出逐原子比较。

**完成条件**：三算例溶剂化能、逐原子势、能量分量与 APBS 一致（容差同上）；ion 的溶剂化能随 h 加密趋近 Born −138.4 kT（只记录，不设门槛）。

> 3.9、3.10、Phase 4 的详细设计见 `docs/JAXPBSA_2_0_DESIGN_3_9_TO_4.md`（2026-12-02）；本文件下列条目保留为任务索引。

## Task 3.9：批处理接回（✅ 2026-12-02 完成）

**内容**：`standalone.py` 新增按（网格形状、dtype、原子容量）分组的批量入口；padding 原子与零电荷原子显式区分（padding 原子挪到盒外，零电荷原子照常参与介电）；轨迹仍走现有 `solve_trajectory`。

**测试**：批量结果与逐个求解逐位相等（CPU fp64）；padding 不改变介电图；记录每组编译次数。

**完成条件**：上述测试通过；CPU 上给出编译次数与每帧时间（只记录）。GPU 显存测量依赖下面的环境问题。

**实施记录（2026-12-02）**：入口放在新模块 `pb/batch.py`（不改 `standalone.py`）。逻辑分组键保持形状/h/dtype/容量；为满足 CPU fp64 逐位相等，原点作为静态子组分别编译，不采用公共原点平移。3 分子 49³ 基准冷编译 3 次、热编译 0 次、热中位数 0.417 s/帧；势、原子势、迭代与能量均逐位相等。证据：`experiments/2026-12-02_jaxpbsa2_batch/README.md`。

## Task 3.10：完整 profiling 与第一项 CUDA 算子

**GPU 环境**：~~阻塞项~~ 已解除。2026-12-02 实测（181）：`openmm_dev` 启动时仍打印 `jax_cuda12_plugin` 0.11.1 与 `jaxlib` 0.10.2 不兼容的警告，但 JAX 后端为 `gpu`、设备 `CudaDevice(id=0)`（2080 Ti），GPU 可用；用户 2026-12-02 原话："这个 没问题。。。 我试验过了"。此前“JAX 只能走 CPU”是 Claude 只看警告、未实测得出的错误结论，已更正。

**内容**
1. 扩展 `scripts/profile_stages.py`：场组装、外边界、参考边界、PDE、能量归约、完整调用分别计时；网格 × 分子 × 精度扫描。编译、首帧、稳态、含 I/O 分开报。
2. 按实测占比选第一项算子（候选：面通量 stencil + 向量更新、V-cycle 数据搬运、表面栅格化、分块库仑边界）。
3. JAX FFI 接入：原语级对拍（同输入逐位或给出舍入依据）→ 端到端在相同方程、精度、终止条件、输出下比较用时、收敛、峰值显存。
4. 4090 / 5090 上跑之前，先给计划表（命令、节点、卡、预计耗时、可否续跑、输出目录）并说明“这批结果决定什么”，等用户说“跑”。

**完成条件**：profiling 表进 RESULTS；第一项算子原语对拍通过、端到端差异记录在案；默认执行路径的选择交用户。

---

## Phase 4：导数与可替换算法

| # | 内容 | 测试 / 完成条件 |
|---|---|---|
| 4.1 ✅（2026-12-03） | 新增 `solve_state_diff`，用 `jax.lax.custom_linear_solve` 包装线性 PCG；固定离散场上的伴随：dE/dq、dE/dε、dE/dκ̄²、dE/dg | 12 个梯度/诊断测试通过；q/20 随机 ε 面/20 随机 κ̄² 节点/20 随机壳层点与 fp64 中心差分一致；联合回归 41 passed。见设计稿 §3、RESULTS §25 |
| 4.2 ✅（2026-12-03） | 新增 `pb/forces.py`：gaussian + spl2/spl4 两态能量坐标梯度，支持 zero/dh_netcharge/mdh/sdh 边界 | 12 个力测试通过；ion/dipole/S4 配体与 fp64 中心差分一致；平移诊断净力比约 1e-14；binary/fraction/gaussian_gap 明确拒绝；联合回归 67 passed。见设计稿 §4、RESULTS §26 |
| 4.3 ✅ CPU 部分（2026-12-03） | 新增对称 Chebyshev V-cycle 与常系数 DST-I 预条件器；界面感知 MG 决定不实施 | 19 个冻结问题 × 4 方法全部收敛；MG 相对 Jacobi 稳态几何平均 3.71×，Chebyshev/DST 相对 MG 0.763×/0.130×；默认路径不变。联合回归 50 passed。GPU 时间与峰值显存仍待测，见设计稿 §5.4 |
| 4.4 | 附录 §8 批次 3/4 其余功能（三轴不等间距挂起，用户 2026-12-02 原话："先挂起来  暂时不做"）：一般离子组成与 `npbe`、派生场（`lap/edens/ndens/qdens`）、`calcforce`、`APOLAR`、YAML/JSON、`mg-para`、其他求解家族 | 按实际用例逐项立项，每项先写细化计划；记录已解析 / 已执行 / 已对拍 / 性能实测四类证据 |

## 建议顺序

3.6 → 3.7 → 3.8（都是 APBS 可对拍、只用 CPU）→ 3.9 → 4.1 → 3.10、4.3 → 4.2 → 4.4。

## 未确认（Claude 推断）

- focusing 能量口径已于 2026-12-02 核实：盒内原子用当前层势，盒外原子继承上一层能量，线性总能为该 `qfEnergy` 的 ½；见 Task 3.6 补节。
- 3.8 溶剂化能的容差写的是执行时的初值，依据还要用实测数据补。
- ~~3.10 需要的 GPU 环境~~ 已由用户确认、181 实测可用（2026-12-02）。
