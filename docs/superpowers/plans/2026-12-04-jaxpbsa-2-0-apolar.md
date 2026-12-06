# JAXPBSA 2.0 Phase 4.4：APOLAR（非极性溶剂化）细化计划

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans。

> **状态（2026-12-04）：E1、E2、E3 完成**（E3 用户原话："可以 写吧"）。 结果见 RESULTS §32、对拍 README §16。§6 未核实第 1 项已核实：`formats/pqr.py` 保留原子名与残基名。WCA 的 chi 按几何判据逐原子在其积分网格上计算（未用全局缓存）。

2026-12-04 · 接设计稿 `docs/JAXPBSA_2_0_DESIGN_3_9_TO_4.md` §6 表 APOLAR 行、附录 §5。用户 2026-12-04 原话："好的 然后 你继续 往下干"（回应“下一步建议 APOLAR”）。

## 1. APBS 定义（快照源码，2026-12-04 已读）

- **输入**（`generic/apolparm.c`、`nosh.c:1324-1370`）：`apolar name X … end`；`bconc dpos gamma grid(3) mol press sdens srad srfm(sacc) swin temp` **全部必填**（`APOLparm_check`）；`calcenergy no|total|comps`、`calcforce no|total|comps`；`dime/glen` 只警告。`srfm` 只接受 `sacc`。
- **初始化**（`routines.c:5043-5284` `initAPOL`）：Vclist 最大半径 `sradPad = srad + 2·dpos`，`CLIST_AUTO_DOMAIN`；Vacc 用 `sdens`。`bconc ≠ 0` 时必须有参数文件且含 `WAT OW`（或 `WAT O`），取其 ε、半径为水的 ε、σ。
- **Vclist 自动区域**（`vclist.c:95-160`）：原子**中心**包围盒 ± 1.42·(r_max + sradPad)。
- **SASA**（`vacc.c:735-960`）：参考球点数 `ceil(4π(r_max + sradPad)²·sdens)`（`vacc.c:200-207`）；每原子 SAS 点 = `(R+srad)·ref + pos`，被其他任一原子 `d² < (R_j+srad)²` 挡住即不计（`ivdwAccExclusCache`，不含自身）；面积 `4π(R+srad)²·n_acc/n_ref`；R < VSMALL 面积 0。`|gamma| ≤ VSMALL` 时 SASA 记 0。
- **SAV**（`vacc.c:1546-1640` `Vacc_totalSAV`）：在 Vclist 包围盒上按 `grid` 间距（`setgrid` 恒为真）以 `x = lower; x <= upper; x += h` 浮点累加取点，端点（|x − 端| < VSMALL）权重 ½，积分 `Σ w·(1 − ivdwAcc(x, srad))·hx·hy·hz`。`|press| ≤ VSMALL` 时记 0。
- **WCA**（`vacc.c:1650-1830` `Vacc_wcaEnergyAtom`）：每原子在 `[int(pos − 14), int(pos + 14)]`（**赋给 int，截断取整**）上按 `grid` 取点、端点权重 ½、`r > 14` 跳过；`chi = ivdwAcc(x, srad)`；σ = R + σ_wat，ε = √(ε·ε_wat)；`r ≥ σ`：`chi·bconc·ε·(−2σ⁶/r⁶ + σ¹²/r¹²)`，`r < σ`：`−ε·chi·bconc`；乘 `hx·hy·hz`。
- **能量**（`routines.c:5285-5340` `energyAPOL`、`3322` `printApolEnergy`）：`total = γ·SASA + p·SAV + WCA`（kJ/mol；γ 为 kJ/mol/Å²，p 为 kJ/mol/Å³）；`calcenergy comps` 只打印“不能算分量”；逐原子 SASA 与 γ·SASA_i、逐原子 WCA 12 位，总 SASA / SAV / WCA 为 `%g`，总非极性能 12 位；`PRINT apolEnergy` 按块加减，12 位。
- **参数文件**（`valist.c:615-700`、`routines.c:120-175`）：`read parm flat FILE` 后，PQR 原子的电荷、半径、ε **全部**按（残基名, 原子名）由文件覆盖，找不到即失败——对 ELEC 同样生效。

## 2. Task E1：APOLAR 解析、SASA、SAV、`PRINT apolEnergy`（不需要参数文件）

- `apbs/input.py`：解析 `apolar name X … end` 为 `ApolarCalc`，必填项照 `APOLparm_check`；`PRINT apolEnergy` 解析与引用检查；`bconc ≠ 0` 且无 `read parm` 时列为错误（同 APBS）。
- 新建 `apbs/apolar.py`（主机 numpy fp64）：`clist_domain`、`apolar_ref_sphere`、`atom_sasa`、`total_sav`、`wca_energy_atoms`（E2 用）、`apolar_energy`。
- `apbs/run.py`：APOLAR 块结果（逐原子 SASA、总 SASA、SAV、WCA、总能 kJ/mol）与 `PRINT apolEnergy`。
- 测试（先写，`tests/test_apbs_apolar.py`）：单球 SASA = 4π(R+srad)²（全部点可及）；两球遮挡；SAV 对单球随网格加密趋近 4/3π(R+srad)³（只记录误差，梯形端点权重核对）；Vclist 区域；`gamma`/`press` 为 0 时对应项为 0；解析缺项报错。
- 对拍（APBS 3.4.1）：ion、dipole、s4lig，`bconc 0`，γ = 0.0226778、p = 0.2394（APBS 示例常用值），grid 0.5/0.25，dpos 0.2，sdens 10。比较逐原子 SASA（12 位）、总非极性能（12 位）；SAV/WCA 总值日志只有 6 位，按打印精度比较。

## 3. Task E2：`read parm flat` 与 WCA

- `formats/vparam.py`：读 flat 参数文件（`RES ATOM charge radius epsilon`，`#` 注释）；`apbs/run.py`：有 `read parm` 时按名字覆盖 PQR 原子的 q、R、ε（ELEC 同样使用），找不到即报错（同 APBS）。`formats/pqr.py` 需保留残基名与原子名（先核实现状）。
- WCA 按 §1 逐原子积分；`chi` 由 ivdwAcc 在全部原子上的几何判据给出（采样点超出 Vclist 区域时 APBS 视为可及，几何判据在区域外也为 1，两者一致——区域边距 1.42·(r_max+sradPad) ≥ R+srad）。
- 对拍：用参数文件里存在的残基/原子名构造算例（如 ALA 二肽片段），`bconc 0.033428`（APBS 示例），比较逐原子 WCA（12 位）与总能。

## 4. Task E3（另行排期）：APOLAR 力

`forceAPOL`（`routines.c:5343-`）用 `dpos` 有限差分 SASA/SAV 与解析 WCA 力，待 E1/E2 完成后另写计划。

## 5. 完成条件与文档

- E1、E2 测试通过；对拍报告齐全且在打印精度内（或定位到第一处不同）。
- 文档：对拍 README §16、STATE、CHANGELOG、RESULTS 新节、设计稿 §6、附录 §5、ledger、commit 草稿。

## 6. 未核实

- `formats/pqr.py` 是否保留残基/原子名；PQR 中带链 ID 时 APBS 的名字解析（`Valist_readPDB_throughXYZ`）。
- `Vacc_totalSAV` 中 Vclist 网格查找与几何判据是否在所有采样点上一致（以对拍为准）。
