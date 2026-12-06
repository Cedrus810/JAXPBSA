# JAXPBSA 3.0 M10：粒子静电——开放边界库仑、周期 Ewald 参考、PME（2026-12-05，181 CPU fp64）

用户原话（2026-12-05）："开干 M10"。计划：`docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-m10.md`。
代码：`jaxpbsa/particle/`
- `cell.py`：晶胞工具与 `Exclusions`；
- `direct.py`：`coulomb_open`；
- `ewald.py`：`ewald_reference`、`common_terms`；
- `pme.py`：`PME`、`neighbor_pairs`、`cell_gradient`。

单位 Å、e、kcal/mol，k = 332.063713。

## 结果（`probe_m10.json`，`probe_m10.py`）

| 检查 | 结果 |
|---|---|
| Ewald 参考 vs NaCl Madelung（立方常规胞，α = 0.5/0.8） | 相对误差 ≤ 2.8e-16 |
| 同上，α = 1.1 | 1.5e-10（k_max = 8 对这个 α 偏小） |
| 同上，FCC 原胞（三斜，2 离子） | 0 |
| CsCl Madelung | 5.6e-13 |
| 单电荷 + 中和背景 vs Wigner 常数 ξ = 2.837297 | ≤ 1.3e-16 |
| Ewald 参考 α 无关（24 原子三斜盒，中性/净电荷 +1.3，α = 0.25/0.3/0.35） | ≤ 3.8e-16 |
| **对 OpenMM 8.5.2**（Reference 平台，tol 1e-8；含完全排除和 1/1.2 缩放、净电荷、三斜盒用 OpenMM PME） | 能量相对 ≤ 5.2e-10；力最大差 7.5e-7 kcal/mol/Å（力量级 50）。OpenMM 的排除、1-4 缩放、净电荷背景约定与本实现一致 |
| PME vs Ewald 参考（α = 0.65，r_c = 5.5 Å，三斜，K/p 扫描） | 能量相对误差：K16 p4 6e-3 → K24 p6 2.8e-5 → K32 p6 4.0e-6 → K32 p8 5.5e-8 → K48 p8 5.4e-8。力误差：0.72 → 4.6e-3 → 1.1e-3 → 5.2e-5 → 4.5e-5 |
| PME 收敛后的下限 | 由实空间截断决定：`cutoff_jump_bound` = 2.2e-5 kcal/mol |
| PME NaCl 2×2×2（立方） | 3.8e-8 |
| PME NaCl FCC 原胞 3×3×3（三斜） | K24 p6 5.8e-7，K32 p8 4.9e-7 |
| PME 整体平移不变性（K32 p6，8 个亚格点平移） | 能量相对极差 2.2e-6，与 PME 插值误差同量级 |
| 晶胞导数 ∂E/∂box（分数坐标固定）vs 中心差分（δ = 1e-4） | 参考 7.8e-10，PME 1.7e-9（梯度量级 13） |
| Euler 关系 tr(∂E/∂ε) = −E | 参考 6.6e-15；PME K32 p6 3.2e-5（有限网格不严格齐次） |
| NaCl PME dE/dL vs 解析 −E/L | 1.2e-6 |
| 邻居表 capacity = 20（实际 114 对） | `overflow=True`，能量照常返回（缺项）。不拦运行 |
| 大盒极限（6 原子中性团簇，含排除）：Ewald − 开放边界直接和 | 真空表面项（ε′ = 1）：L = 20/40/80 Å 时 −3.3e-2 / −1.0e-3 / −3.2e-5，约按 L⁻⁵ 下降。tin-foil：−0.48 / −0.056 / −0.0069，约按 L⁻³（偶极像） |
| 开放边界直接和（含排除）vs 手算 | 0 |
| 计时：3000 原子、40 Å 立方盒、K48 p6、r_c 9 Å（29.4 万对） | 邻居表 0.24 s（O(N²) 稠密构建）；能量 + 力 0.055–0.060 s（jit 后）；首次含编译 1.4 s。结束时负载 51 |

测试：`tests/test_v3_m10.py` 9 passed（`pytest_m10.log`，98 s）。3.0 全套同批重跑 74 passed（967 s，`pytest_v3_all.log`）。

## 过程记录

- `sanity.log`：首次端到端检查。PME 第一次用 r_c = 2.8 Å，NaCl 最近邻距离是 2.82 Å，所以实空间一对也没有（n_pairs = 0），误差 0.48%。改成 2×2×2 超胞后正常。
- `probe_defg.log`：第一轮 PME 参数 α = 0.3、r_c = 6.0。r_c 超过三斜盒最小垂直宽度的一半（11.86/2），程序报告 `cutoff_ok=False`；而且 erfc(α r_c) = 1.1e-2，误差被实空间截断主导（0.28%，不随网格下降）。换成 α = 0.65、r_c = 5.5 后见 `probe_def2.log`，最终数字以 `probe_m10.json` 为准。
- `probe_abc.log`：OpenMM 的 Ewald 方法不支持三斜盒（报错原文："NonbondedForce: Ewald is not supported with non-rectangular boxes.  Use PME instead."）。所以 OpenMM 对照分两部分：长方盒用 OpenMM Ewald，三斜盒用 OpenMM PME（tol 1e-8）。改后的结果在 `probe_c.log`。
- `probe_m10.json` 由最后一次完整运行（`probe_m10.log`）写出，包含全部各段。

## 范围与限制

- 邻居表 O(N²) 构建，没有做单元格列表。实空间只取最小像，要求 r_c ≤ 最小垂直宽度的一半；不满足时只报 `cutoff_ok=False`。
- 截断处的能量跳变没有平滑，界由 `cutoff_jump_bound` 给出。
- 公开 API（nm/kJ/mol 的 Engine 封装）未做，目前只有内部单位的函数。PB 与粒子法的组合（Ewald 分裂）也未做。
- PME 插值用基数 B 样条 M_p（默认 p = 6），没有用细化稿 §7 原写的 APBS spl4 映射。理由见计划 §0。
