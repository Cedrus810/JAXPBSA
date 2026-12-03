# JAXPBSA 2.0 Phase 3 Task 3.4：线性盐（APBS 输入路径）细化计划

2026-12-02 · 上级计划 `docs/superpowers/plans/2026-12-01-jaxpbsa-2-0.md` Phase 3 表 3.4 · Spec：附录 §2 `ion`、§3 离子可及

用户 2026-12-02 原话："可 总之我继续往前进"。本计划写完直接执行，不等审阅。

## APBS 定义（快照源码）

- `vpbe.c:395-400`：I = ½Σ cᵢqᵢ²；Σ cᵢqᵢ ≠ 0 时报“counterion charge imbalance”并失败；`maxIonRadius` 取全部离子半径的最大值。
- `vpbe.c:432-447`：κ² = 8π N_A e_c² I /(1000 ε_w k_B T)（换算到 Å⁻²），zkappa2 = ε_w·κ²。
- `vpmg.c:450-466`：`ccf = zkappa2 × kappa`，`kappa` 是 0–1 的离子可及度（`fillcoCoefMolIon`：r + irad 膨胀的 vdW 球内为 0，其余为 1）。`write kappa` 写的就是这个可及度。
- 所以 APBS 的 κ̄² 在可及区是常数 ε_w κ²，与局部 ε 无关；JAXPBSA MM/PBSA 路径用的是 ε(r)·κ²（`surface.build_maps`），两者只在平滑壳层里不同。APBS 输入路径照 APBS 定义。

## 改动

| 文件 | 改动 |
|---|---|
| `jaxpbsa/apbs/input.py` | `ion` conc>0 不再列为未支持；离子净电荷 Σcq ≠ 0（相对 1e-12 M）列为未支持；新增 `ionic_strength(e)`、`max_ion_radius(e)` |
| `jaxpbsa/apbs/run.py` | κ̄² = `sdie·debye_kappa2(I, sdie)` × `ion_access_apbs(...)`；`write kappa` 写可及度；结果里加 `zkappa2` |
| `scripts/apbs_compare.py` | `--salt C` 加一对 ±1 离子（半径 2.0 Å），APBS 写 `kappa`；比较可及度逐点相等；“APBS 常数下”的第二次求解（源项 ÷ 常数比，κ̄² = APBS 日志 zkappa2 × 可及度）用于判定离散误差 |

## 测试（TDD）

1. 平衡的 ±1 离子对不再被列为未支持；单一 +1 离子以“电中性”理由列出（原参数化测试的 `ion` 一项保持通过）。
2. `mg-dummy` + 盐：写出的 `kappa.dx` 与 `ion_access_apbs` 逐点相等。
3. `run_input` + 盐：`zkappa2` = `sdie·debye_kappa2(0.15, sdie)`；收敛；单态能低于同输入无盐（盐屏蔽使正离子周围势降低）。

## 完成条件

- 三个算例（ion、dipole、s4lig）加 0.15 M 盐：APBS `kappa` 可及度逐点相等。
- 用 APBS 常数再解一次后：场最大差/峰值、APBS 势相对残差 ≤ 1e-5（用户 2026-12-02 定的容差）。
- 记录 JAXPBSA 与 APBS 的 zkappa2 之比（预期与源项常数比同源）。

## 未确认（Claude 推断）

- zkappa2 之比应约等于 1.0004977（同样来自 kT 常数），另含 N_A 取值的 7e-7 差；以实测为准。
