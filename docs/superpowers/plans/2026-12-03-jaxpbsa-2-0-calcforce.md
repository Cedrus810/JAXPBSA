# JAXPBSA 2.0 Phase 4.4：`calcforce comps/total` 与 APBS 力对拍 细化计划

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans。

> **状态（2026-12-04）：C1、C2 完成。** 用户 2026-12-04 原话："好的我们继续"。结果见 RESULTS §29、对拍 README §13。实施偏差：(1) C2 改用 `PRINT elecForce` 的 12 位逐原子输出（§5 已核实），逐原子判据不受日志 4 位限制；(2) `run_input` 的力直接用 `forces_ref`（APBS 公式）在本块电势上计算，C1 已证明与 JAX 精确导数一致；(3) ion 力在零附近，改用绝对差；(4) 表面 spl4 的 C1 判据 5e-5 依据是多项式求值噪声的实测量化。

2026-12-03 · 接 `docs/superpowers/plans/2026-12-03-jaxpbsa-2-0-srfm-spline.md`（已完成）与设计稿 `docs/JAXPBSA_2_0_DESIGN_3_9_TO_4.md` §4.3 末条、§6 表 `calcforce` 行。用户 2026-12-03 原话："你写好计划我就下班"（计划写好后待用户开工指令）。

**目的**：把 4.2 / 4.4 的 JAX 坐标力拆成 APBS 的 qf/db/ib 三个分量，与 APBS 3.4.1 `calcforce comps/total` 逐原子、逐分量对拍；放开 APBS 输入里的 `calcforce`。

## 1. APBS 定义（快照源码，2026-12-03 已读）

| 分量 | 源码 | 公式（APBS 内部单位 kT/Å，打印时 × kT(kJ/mol)） | 与精确导数的关系 |
|---|---|---|---|
| qf | `vpmg.c:6049-6092` `Vpmg_qfForce` → `qfForceSpline1/2/4`（`:6093`、`:6229`、`:6341`） | spl2：`F += q·dB(χ)·B·B·u/h`，`χ = 1.5 + i − x/h`；**不乘 ½** | 能量 ½ρᵀA⁻¹ρ 对 ρ 路径的导数（对称 ⇒ 系数 1）。chgm ≠ spl2 时只警告；spl0 走三线性 `qfForceSpline1` |
| db | `vpmg.c:5793-6047` `Vpmg_dbForce` | 每节点 u_ijk × Σ₆面 ∂H/∂x·(u_nb − u_ijk)/h²，最后 × `−h³·Δε·½/zmagic`；∂H/∂x = H · `Vacc_splineAccGradAtomNorm(4)`（∂ln s/∂x_atom） | 每个面被两端节点各算一次 ⇒ = ½Σ_f ∂ε_f/∂x·(Δu_f)²·h/zmagic，即 −∂E/∂ε 链式；与精确导数代数相同 |
| ib | `vpmg.c:5629-5791` `Vpmg_ibForce` | LPBE：`F += zkappa2·u²·κ_ijk·∇ln s`，最后 × `½·h³/zmagic`；只对 R+irad+w 球内节点 | = −∂E/∂κ̄² 链式（κ̄² = zkappa2·access） |

关键约束（照搬，测试覆盖）：
- db/ib 只对 `srfm spl2/spl3/spl4`；`srfm mol/smol` 打印 "Skipping" 并返回 0（不计入）。
- db：原子到任一盒面距离 ≤ R+w+srad 时**不计**；索引范围碰到 1 或 n−2 时 `return 0` → `VASSERT` 失败、APBS 中止。算例的盒要留够余量。
- qf：原子到盒面 ≤ h 时不计。ib：零离子强度时为 0。`partID == 0`（focusing 分区外）不计。
- 归一化梯度在 |d − (R±w)| < VSMALL 时取 0；`VASSERT(mychi > 0)`。
- 输出：`calcforce comps` 的逐原子 qf/db/ib **只在日志打印，`%4.3e`（4 位有效数字）**（`routines.c:1935-1950`）；`--output-file … --output-format=flat` 只对 `calcforce total` 写分子净力 `%1.12E`（`routines.c:2379-2391`，3.4.1 `--help` 已确认有该选项）。`PRINT elecForce` 的粒度执行时先读 `routines.c:3397` `printForce` 再定是否使用。
- 溶剂化力 = 溶剂块 − 参考块（sdie = pdie、无盐：db、ib 均为 0，只剩 qf）。

## 2. Task C1：JAX 分量分解与 APBS 公式参照（不跑 APBS）

**文件**
- `jaxpbsa/pb/forces.py`：`force_fn` 增加分量输出 `qf/db/ib`（kcal/mol/Å）。做法：同一能量函数，分别只让 ρ、面介电、κ̄² 三条路径保留坐标依赖（其余 `stop_gradient`），各求一次梯度；三者之和应等于总梯度（边界项另列 `bc`，零边界时为 0）。现有 `force_kcal_mol_A` 不变。
- `jaxpbsa/pb/forces.py` 或新模块：`constants="jaxpbsa"|"apbs"`，APBS 常数沿用 `apbs/constants.py`（源项比、zkappa2、SI/cgs l_B），只用于对拍；默认不变。
- 新建 `jaxpbsa/apbs/forces_ref.py`（主机 numpy fp64）：逐行照抄 `qfForceSpline2/4`、`Vpmg_dbForce`、`Vpmg_ibForce`、`Vacc_splineAccGradAtomNorm/Norm4`，输入为给定的 u、面图、κ 图与原子；含上面的全部跳过/中止条件（中止改为抛异常，信息照 APBS）。

**测试（先写）**
1. 分量和 = 总力（fp64，舍入级）。
2. 在同一个 JAX 收敛解 u 上，`forces_ref` 的 qf/db/ib 与 JAX 分量逐原子一致（判据：fp64 PCG tol 1e-12 下实测后定，预期 ~1e-9 相对；依据写进测试注释，不预设）。
3. 跳过条件：盒边原子 db = 0；`srfm mol` 的 db/ib 为 0 并给出提示；零盐 ib = 0。
4. 参考态（均匀介电、无盐）db = ib = 0。

## 3. Task C2：APBS 3.4.1 对拍

- `apbs/input.py`：放开 `calcforce total/comps`（只配 `srfm spl2/spl4`；`mol/smol` 照 APBS 允许但 db/ib 记 0 并写入 notes）；`run.py` 输出逐原子分量与净力（kJ/mol/Å 与 kT/Å）。
- `scripts/apbs_compare.py`：`--force comps|total`，生成溶剂 + 参考两个 ELEC 块（同网格、`bcfl zero`、`srfm spl2/spl4`、`chgm spl2/spl4`），解析日志 `mgF qf/db/ib` 与 flat 文件净力；JAX 用 APBS 常数求同一组量。
- 算例：ion、dipole、s4lig × srfm spl2/spl4 × chgm spl2/spl4，dipole 另加 0.15 M（ib 非零）。盒按 db 约束加大（ion/dipole 65³ h 0.5 已够：盒半宽 16 Å；s4lig 按实际最大原子到盒面距离核查）。181 CPU，一次一个进程。
- 判据（先报告，基线跑完后冻结，不预设）：
  - 逐原子分量：APBS 打印 4 位有效数字，比较 |Δ| 与 0.5e-3·|F_APBS| + 场误差传播量；
  - 分子净力（12 位）：|ΔF_net| 相对 Σ|F_i|；
  - 不在预期内时，先把 APBS 写出的 pot.dx 喂给 `forces_ref`，定位是势差还是公式差（附录 §8 末段顺序），不调参数。

## 4. 完成条件与文档

- C1 测试通过；C2 全部算例报告齐全，判据冻结并写明依据。
- APBS 输入 `calcforce` 放开，`test_apbs_input` 中“calcforce 未支持”用例改为仍未支持的组合。
- 文档：对拍 README §13、STATE、CHANGELOG、RESULTS 新节、设计稿 §4.3 / §6、ledger、commit 草稿。

## 5. 未核实

- ~~`PRINT elecForce` 的输出粒度~~ **已核实（2026-12-04）**：`routines.c:3675` `printElecForce` 在 `calcforce comps` 时逐原子打印 `  qf  n  %1.12E ×3`、`ib`、`db`、`tot`，以及 `tot all`（12 位）。C2 改用 `PRINT elecForce solv - ref end` 直接取溶剂化力的逐原子分量，判据不再受日志 4 位限制。
- ~~`Vacc_splineAccGradAtomNorm4` 的截断~~ **已核实（2026-12-04）**：`vacc.c:1049-1140`，χ ≤ 0 返回零梯度，χ > 1 截为 1 但 mygrad 不截；JAX `clip` 在 χ>1 舍入区给 0 梯度，差在多项式求值噪声量级（~1e-10），C1 的公式参照照搬 APBS。
- APBS 3.4.1 可执行文件与 3.5 快照在力代码上的差异——以对拍结果为准。
