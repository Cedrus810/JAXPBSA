# JAXPBSA 2.0 Phase 4.4：`npbe` 与一般离子组成 细化计划

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans。

> **状态（2026-12-04）：D1、D2 完成。** 用户 2026-12-04 原话："好了我们继续"（会话中断后）。结果见 RESULTS §30、对拍 README §14。实施偏差：(1) Newton 增加“全步残差减半即接受”，修复能量 Armijo 近收敛停滞；(2) `npbe + calcenergy comps` 也列为未支持（分量输出按线性公式）；(3) 算例 ion ×3 只跑 `srfm mol`。

2026-12-04 · 接设计稿 `docs/JAXPBSA_2_0_DESIGN_3_9_TO_4.md` §6 表“一般离子组成与 `npbe`”行、总设计 §数学和求解策略、附录 §2 `npbe` 行。用户 2026-12-04 原话："可以 继续往下做"（回应“下一步建议 `npbe`”）。

## 1. APBS 定义（快照源码，2026-12-04 已读）

- **方程的离子项**（`pmgc/mypdec.c` `eval_boltzmann_vec`、`mg/vpmg.c:450-466`）：系数 `ccf = zkappa2 · κ`（κ 为离子可及度），离子标度 `s_j = c_j · zks2`，`zks2 = 0.5/I`（`vpmg.c:178-182, 355-359`）。
  `c(u) = ccf · Σ_j (−s_j q_j) · exp(clip(−q_j u, −85, 85))`；Jacobian `dc(u) = ccf · Σ_j s_j q_j² · exp(同一截断)`（截断段 c 平而 dc 不为 0）。常数 `SINH_MIN/MAX = ±85`（`mypdec.h:66-67`）。`ccf` 为 0 的点两者都为 0。
  - 1:1 等浓度：`s = ½`，`c(u) = ccf·sinh u`，与现有 `nonlinear.npb_newton` 的方程相同。
  - 归一化：`Σ_j s_j q_j² = 1`，所以 c′(0) = ccf，小 u 退回 LPBE。
- **能量**（`vpmg.c:1273-1300` `Vpmg_energy`）：有盐时 `total = qf − diel − qm`；零盐时 `total = ½·qf`。
  - `qf`：`Vpmg_qfEnergy`，Σ q u（spl2 为体积分），**不乘 ½**；
  - `diel`：`Vpmg_dielEnergy`，½Σ ε(Δu)²·h/zmagic（已有 `observables.dielectric_energy_kT`）；
  - `qm`（`vpmg.c:1426-1543` `Vpmg_qmEnergyNONLIN`）：`h³/zmagic · Σ_{pvec·κ > VSMALL} κ·zks2′·Σ_j c_j (Vcap_exp(−q_j u) − 1)`，`zks2′ = 0.5·zkappa2/I`，即 `h³/zmagic · Σ κ̄² Σ_j s_j (e^{−q_j u} − 1)`。`Vcap_exp` 截断在 ±85（`vcap.h:72-77`），**发生截断时 APBS VASSERT 中止**。
- 求解：APBS 用 PMG Newton（`VSOL_Newton`）到 `etol`；我们只比较收敛解，不复现迭代。
- 3.4.1 可执行文件与 3.5 快照在 `eval_boltzmann_vec`（快照为重构版）上可能有实现差异，以对拍为准。

## 2. Task D1：一般离子的 Newton（JAX）

**文件**：新建 `jaxpbsa/pb/nonlinear_ions.py`，现有 `nonlinear.py`（1:1 sinh、`NPB_U_CLIP` 延拓）**不动**。
- `ion_terms(charges, conc)` → `(q_j, s_j)`，校验电中性（同 `input.py` 口径）与 `Σ s_j q_j² = 1`。
- 离子项 `f(u) = Σ_j (−s_j q_j) bexp(−q_j u)`，`bexp` 在 |x| ≤ U 为 exp，超出按一阶延拓（与现有 `_bsinh` 同理由：泛函保持凸、C¹，阻尼 Newton 全局收敛）；原函数 `G(u) = Σ_j s_j (bexp_int(−q_j u) − 1)` 与 f 严格对应。U 取现有 `NPB_U_CLIP = 30`。
- `npbe_newton_ions(ex, ey, ez, kbar2, b, u_start, mask, h, q_j, s_j, *, tol, inner_tol, max_newton, max_iter, use_mg, …)`：结构照搬 `npb_newton`（fp64 外层、对 E 的 Armijo、内层 PCG/MG 用 `κ̄²·f′(u)`），返回 `(u, iters, relres, converged, max_abs_qu_ion)`——最后一项是离子区 max|q_j u|，**用于报告延拓段（>U）或 APBS 截断（>85）是否被触发**。
- `npbe_energy_components_kT(u, rho|coords,q, eps faces, kbar2, grid, zmagic, q_j, s_j)` → `{qf, diel, qm, total}`，按 APBS 定义（有盐 `qf − diel − qm`，零盐 `½qf`）。

**测试（先写，`tests/test_pb_nonlinear_ions.py`）**
1. 1:1 等浓度时 `f = sinh`、`G = cosh − 1`；`npbe_newton_ions` 与现有 `npb_newton` 同一问题的解一致（判据实测后定）。
2. 2:1（Mg²⁺ 0.05 M + Cl⁻ 0.1 M，I = 0.15）：`Σ s q² = 1`；f 不再是奇函数；残差到 tol；与 fp64 有限差分验证 Jacobian。
3. 弱场极限：源项缩到 1e-4 倍时 NPBE 解与 LPBE 解相对差 ~ O(u²)。
4. 延拓触发报告：构造离子区 |u| > U 的初值/问题，`max_abs_qu_ion` 如实给出。
5. 能量分量：零盐 `total = ½qf`；1:1 小场下 `qf − diel − qm` → 线性能量。

## 3. Task D2：APBS 输入路径与对拍

- `apbs/input.py`：`npbe` 放开（仅 `mg-manual`；`mg-auto` 的分区 qm 能量与 `extQmEnergy` 未实现，列出）；`calcforce` + `npbe` 先列为未支持（ib 的非线性分支未实现）。
- `apbs/run.py`：`npbe` 时用 D1 求解（初值为 LPBE 解，同现有做法），能量按 §1，结果写 `max_abs_qu_ion` 与延拓/截断标志。
- `scripts/apbs_compare.py`：`--equation npbe`，模板 `lpbe → npbe`，离子组成参数化（`--ions "1:0.15:2.0,-1:0.15:2.0"` 形式：价数:浓度:半径）。
- 算例（181 CPU，APBS 3.4.1，`srfm mol` 与 `srfm spl2` 各一套，`bcfl zero`）：
  - dipole × 1:1 0.15 M；dipole × 2:1（Mg²⁺ 0.05 + Cl⁻ 0.1）；
  - 强势：单离子电荷 +3（ion 算例改电荷）× 1:1 0.15 M；
  - s4lig × 1:1 0.15 M；
  - 零盐 npbe（应与 lpbe 相同）。
- 判据沿用：APBS 常数下场最大差/峰值 ≤ 1e-5、APBS 势在本方非线性算子下的相对残差 ≤ 1e-5；能量分量 qf/diel/qm/total 逐项报告（APBS 日志 qm/diel 只在 io.mc 有 12 位时用 12 位，否则按打印精度），超出就回源码找第一处不同。每例记录 max|q u|（离子区）与是否触发延拓 / APBS 截断。

## 4. 完成条件与文档

- D1 测试通过；D2 全部算例报告齐全且在判据内（或给出定位到的第一处差异）。
- 文档：对拍 README §14、STATE、CHANGELOG、RESULTS 新节、设计稿 §6、ledger、commit 草稿。

## 5. 未核实

- 3.4.1 的 `Vc_vecpmg` 是否与快照重构版 `eval_boltzmann_vec` 逐项相同（`am_zero` 门控在 ccf 极小时把指数置 0）——以对拍结果为准。
- APBS 日志里 qm/diel/qf 分量的打印位置与精度——首个算例跑完后看日志再定解析。
