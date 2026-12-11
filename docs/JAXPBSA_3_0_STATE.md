# JAXPBSA 3.0 施工状态

2026-12-06 · 交接与现状入口。数字以各证据文件为准，本文件只做汇总。
- 用户原话（2026-12-05）："好的 你写一下state 然后 我咬压缩上下文"
- 用户原话（2026-12-06）："你写了state嘛"：此版按完整交接文档重整，进度表按时间排序。
- 用户原话（2026-12-06）："好的 让我们继续"：做 §8 第 3 项（小尾巴），见 §1。
- 用户原话（2026-12-06）："发布工程 你需要管 然后还有 我们 需要paper补的实验我应该有一个框架给你打了"：见 §1 发布工程、论文补实验两行。
- 用户原话（2026-12-06）："1 你跑起回归 然后就disown 就行了"、"开干  然后看看todo  你读一下"：2.0 全套回归、物理测试补齐；"fulda 你赶快测"：5090 重测。见 §1 末两行。`TODO.md` 是论文线待办，没有 3.0 条目。

## 必读（开工前全部读完）

1. `JAXPBSA_3.0_DESIGN.md`（仓库根）：用户写的总设计稿（Draft 0.1，2026-12-04）
2. `docs/JAXPBSA_3_0_DESIGN_DETAIL.md`：细化稿（Claude 起草）。§2.3 能量定义已按 M05 修订；§3 光滑性表；§5.4 MINRES 的更正；§7 各里程碑；§8 D1–D4 已定
3. `docs/JAXPBSA_3_0_USAGE.md`：公开 API 用法、能量定义、能力表、限制、基准、总稿 §20 对应
4. `docs/JAXPBSA_3_0_M00_BASELINE.md`：M00 基线（§4 末有 2026-12-05 更正）
5. 计划 `docs/superpowers/plans/2026-12-0{4,5,6}-jaxpbsa-3-0-*.md`；证据 `experiments/2026-12-0{4,5,6}_jaxpbsa3_*/README.md`
6. `.commit_drafts/README.md`：待提交草稿索引（#1–#25，均未执行）
7. `~/.claude/CLAUDE.md`、项目 `CLAUDE.md`；2.0 的现状见 `docs/JAXPBSA_2_0_STATE.md`

## 1. 现状（按时间）

| 项 | 状态 | 关键结果 | 证据 |
|---|---|---|---|
| M00 基线 | ✅ | 2.0 回归 27 个文件 258 passed（181 CPU，708 s）。J* 与 ½ρᵀu 单态差只测了溶剂态（结论被 M05 更正） | `docs/JAXPBSA_3_0_M00_BASELINE.md` |
| M01/M02 数据结构、度量、算符 | ✅ | `System` PyTree（nm/e，padding 掩码）；c = h³/4πl_B；∂J/∂v = −c·残差 ≤ 2.5e-16；转置 ≤ 2.9e-18 | `tests/test_v3_m01_m02.py` |
| M03/M04 泛函 IR、状态码 | ✅ | 4 个能量项、`PBModel`、`lower()`；构图与 2.0 力路径逐位相同；NPB J* = APBS qf−diel−qm；`SolveResult` 状态码 | `experiments/2026-12-04_jaxpbsa3_m03/README.md` |
| M06 包络力 | ✅ | 每次 2 次求解（2.0 伴随 4 次）；spl4 表面改为按 t 稳定求值（APBS 单项式写法噪声最高 2.9e-6） | `experiments/2026-12-05_jaxpbsa3_m06/README.md` |
| M07 隐式微分 | ✅ | `custom_jvp` + `custom_linear_solve`，前向与反向，线性与非线性 | `experiments/2026-12-05_jaxpbsa3_m07/README.md` |
| M08 HVP | ✅ | 对力差分 ≤ 4e-7；Hessian 对称 7e-14 | `experiments/2026-12-05_jaxpbsa3_m08/README.md` |
| M05 解析对照 + **能量定义修订** | ✅ | 能量为 **U = ΔJ* − ΔW_out**（非零边界下 ΔJ* 多盒外场能，Born 差 22.8 kcal/mol）；Born/DH/Kirkwood 对照 | `experiments/2026-12-05_jaxpbsa3_m05/README.md` |
| M09 Engine API（P0 收口） | ✅ | `Engine`/`Grid`/`pb_model`（nm/kJ/mol）；padding 处理（sdh 中心） | `experiments/2026-12-05_jaxpbsa3_m09/README.md` |
| M12 响应算符 | ✅（不压缩） | K = ∂²U/∂q²；S4 配体在原子基下不是低秩 | `experiments/2026-12-05_jaxpbsa3_m12/README.md` |
| M13 参数路径 / 反演 | ✅ | dU/dλ、d²U/dλ²；能量与力拟合梯度；合成数据恢复 3.4e-15 | `experiments/2026-12-05_jaxpbsa3_m13/README.md` |
| M10 粒子静电 | ✅ | 开放边界库仑、Ewald 参考（Madelung/Wigner ≤ 6e-13）、PME、晶胞导数；对 OpenMM 8.5.2 能量 5e-10、力 7.5e-7 | `experiments/2026-12-05_jaxpbsa3_m10/README.md` |
| M11 QEq / 诱导偶极 | ✅ | 统一二次泛函；分组电荷约束；投影 CG 与 UNSTABLE 检出；隐式微分；QEq + 线性 PB（包络） | `experiments/2026-12-05_jaxpbsa3_m11/README.md` |
| 整体收口 | ✅ | 精度报告（x64 检测）与 Fast32；`hvp_report`；失败注入；批量；`ParticleEngine`/`PolarizationEngine`；**修 2.0 `apbs_solute_center_radius` 单原子 NaN 力** | `experiments/2026-12-05_jaxpbsa3_consolidation/README.md` |
| GPU 基准（fulda 5090） | ✅ | **MG + DST 参考态**（2026-12-06 库仑边界闭式导数后重测：fp64 114.5 / fp32 19.3 ms，见小尾巴行）：S4 复合物 161×161×193 energy+forces fp64 168 ms / fp32 25.5 ms，HVP 289 / 51 ms，峰值 5.2 / 2.1 GB；fp32 力误差 ≤ 2.7e-5（相对最大力）→ Mixed 不做。**此前 3.0 计时都是 Jacobi**（见 §4 第 7 条）。修：fp32 被 fp64 提升、复合物反向 OOM、非有限输入判定 | `experiments/2026-12-05_jaxpbsa3_gpu/README.md`、`RESULTS.md` §34 |
| 模型参数梯度 | ✅ | `Engine.parameter_gradients`：ε_in、ε_out、盐浓度、w、离子排除半径、线性 PB 温度、NPB 离子浓度；对差分 ≤ 7.5e-8 | `experiments/2026-12-05_jaxpbsa3_consolidation/README.md` |
| egg-box | ✅ | 伪力几乎全来自介电表面；默认 h = 0.05、w = 0.03 nm 时团簇伪力 RMS 201、最大 677 kJ/mol/nm；h = 0.0125 时 6.4 / 23；`Engine.eggbox_report` | `experiments/2026-12-05_jaxpbsa3_eggbox/README.md` |
| ErrorReport | ✅ | `Engine.error_report`：残差、网格噪声、2h、边界、浮点各自估计，不合成；默认设置下网格项大 2–5 个数量级 | `experiments/2026-12-05_jaxpbsa3_error_report/README.md` |
| Kirkwood 2.1% | ✅ 查清 | 平滑偏差含 w² 项，两档线性外推有截距误差；3D 与一维平滑球精确解差 0.03–0.04%（`jaxpbsa/diagnostics/radial.py`） | `experiments/2026-12-05_jaxpbsa3_kirkwood/README.md` |
| 伴随状态 | ✅ | `Engine.energy_grad_report`：修正项 = 隐式 − 包络梯度，自检 ≤ 3.3e-10 | `experiments/2026-12-05_jaxpbsa3_adjoint/README.md` |
| 参考态 DST、批量显存 | ✅ | 参考态（均匀介电、无盐）改 DST 直接解，状态按真残差；批量：配体 B = 8 每样本 3.3 ms，复合物不提速、1.25 GB/样本 | `experiments/2026-12-05_jaxpbsa3_gpu/README.md` |
| P1 扩展（2026-12-06） | ✅ | Thole 阻尼；周期 QEq（PME + 高斯近程修正）；QEq + PB 的 dq*/dR 与 HVP（隐式，很慢）；单元格邻居表 | `experiments/2026-12-06_jaxpbsa3_p1_extensions/README.md` |
| 验证补齐（2026-12-06） | ✅ | 2.0 全套回归 258 passed（同 M00）；变系数制造解经 3.0 `Lowered.solve` 观测阶 2.00（PCG+MG 与 DST）；介电平板对镜像电荷解析解观测阶 1.99、h = 0.125 Å 相对误差 1.0e-4；USAGE §4/§5 过时条目已改 | `experiments/2026-12-06_jaxpbsa3_physics/README.md` |
| 发布工程（2026-12-06） | ✅（tag 待用户） | 包版本 0.1.0 → **1.3.0**（用户原话："好的 这些玩意儿版本号 你写成1.3.0 不写3.0.0"）；`scipy` 补进依赖；wheel/sdist（92 个源文件 + 数据表）与隔离导入；USAGE §9 依赖矩阵、§10 从 2.0 迁移、§11 本机 CI；本机 CI `scripts/ci_local.sh`：2.0 回归 258 passed、3.0 全套 106 passed / 1 skipped | `experiments/2026-12-06_jaxpbsa3_release/README.md`、`experiments/2026-12-06_ci/summary.txt` |
| 论文补实验（2026-12-06/07） | ✅（图 1/2/3/5 已画；SI 合并为 A–K；R-1 回放与归档 2026-12-07 完成，`experiments/2026-12-07_paper_r1/README.md`） | 框架 = 论文审阅稿 v0.5 文末 PENDING 清单；计划 `docs/superpowers/plans/2026-12-06-jaxpbsa-3-0-paper-experiments-and-release.md`。V-1 与 5090 重测已完成。a6-1 帧清单已按接触几何固定（`experiments/2026-12-06_paper_a6/frames.csv`）；等时间取帧的第一版有 4 帧与所在副本的分组不符，另存为 `frames_timegrid.csv`。183 冒烟发现并修复了 fp32 spl4 二阶导的 NaN（fp64 逐位不变，`tests/test_v3_surface_fp32.py`）。用户说"都开炮"后在 fulda 和 183 上跑完；审阅稿回填为 v0.6，RESULTS §35。要点：S4 复合物对 APBS 的一致性与配体同一水平；HVP 与差分耗时相近、更准；复合物界面曲率在 h ≥ 0.35 Å 时被网格相位波动淹没；a6 的能量能区分两种接触态，斜率要做相位平均才能区分，曲率不能区分 | `experiments/2026-12-06_paper_s4/`、`experiments/2026-12-06_paper_a6/` |
| 小尾巴（2026-12-06） | ✅ | `PeriodicQEq.make_energy`（dq*/dR、dq*/dbox、HVP；对差分 3.4e-10 / 3.0e-8）；参考态库仑边界闭式导数 `functional/coulomb_fast.py`：fp64 相对差 ≤ 8.4e-16；S4 复合物 energy+forces 2080 Ti fp32 90.0 → 75.1 ms；**5090 重测 fp64 168 → 114.5 ms、fp32 25.5 → 19.3 ms**，HVP 289 → 245 / 50.9 → 42.4 ms | `experiments/2026-12-06_jaxpbsa3_tails/README.md` |
| 可微 focusing（2026-12-07/09） | ✅ | `jaxpbsa/functional/focus.py`：两层网格、隐式微分、spl4 光滑能量 ½ρᵀΔu 分区、jvp of jvp 方向二阶导；`tests/test_v3_focus.py` 2 passed。S4 界面 h_f 0.125 Å：斜率 −157.6 ± 1.0、曲率 −165 ± 50（均匀 0.35 Å 配对基线 ±31 / ±456，显存 13.4 对 8.4 GiB）；平滑球一维参考：focusing 0.0625 Å 斜率偏差 0.09%、曲率偏差 8.6%；a6 代表帧斜率区分两种几何（差 58，副本间 SD 10–14），曲率不能（差 −3，副本间 SD 26–54）。论文已回填（§2.6、§3.2、§3.4、Table 5/6、Figure 8、SI E.5）。 | `experiments/2026-12-08_focus_p1/README.md`、`experiments/2026-12-07_interface_focus/README.md`、计划 `docs/superpowers/plans/2026-12-07-interface-curvature-focus.md` |
| 论文 v0.8 修订 + 折叠蛋白研究（2026-12-11） | 论文 ✅；PB-CV 冒烟 ✅ | 用户原话："然后接下来的 步骤 是 comment（v0.7 审阅待办和可微 PB 研究备忘录） 开干"。待办 `docs/ONLINE_MMPBSA_PAPER_V07_COMMENTS_20261210.md`；v0.7 备份 `docs/archive/*_20261211.md`；SI Table E5/E6 顺序已改；正文 v0.8：单位 kcal/Å（`experiments/2026-12-11_paper_v08/unit_conversion.md`）、引文 [17–21]、第 288 行理由，处理表见待办 §7。研究备忘录 `docs/DIFFERENTIABLE_PB_FOLDED_PROTEIN_RESEARCH.md` 第 1 步图与第 2 步 E/E* 补环、几何、183 溶剂化体系与 PB-CV 进哈密顿量冒烟已完成（`pbcv.py`：PythonForce + CustomCVForce，FD 7 位一致，1.15 ns/day）；CLN025 试验（2026-12-11，`experiments/2026-12-11_cln025_pbcv/README.md`）：1 ns native/extended 无偏置 MD，U_RF 两态不重叠（−422 ± 10 对 −567 ± 20 kcal/mol）；PB 偏置 MD 每步 2.3 ns/day、MTS 每 5 步 10.6 ns/day，均稳定；提速：MG 友好网格 97³（h0.5，值与梯度不变）+ MTS n=10 → 55.6 ns/day；h1.0 49³ + n=10 → 117 ns/day（无偏置 240）；yayoi39 MTS 对照（PBS 38032）：n=1/5/10 各 1 ns 全部稳定；后半段 U_RF n=5、n=10 一致，n=1 高约 15 kcal/mol（约 2σ），且进入 RMSD 1 Å 亚态，单副本无法区分 MTS 误差与采样，准确度未定；下一步多副本 MTS 对照，然后 U_RF umbrella/metaD 与几何 CV 对照 | `experiments/2026-12-11_folded_pb_research/README.md` |

测试：3.0 全套 `tests/test_v3_*.py`。2026-12-06 最近一次整体重跑 **100 passed, 1 skipped**（2313 s，`experiments/2026-12-06_jaxpbsa3_tails/pytest_v3_all.log`）：跳过的是慢测试 `test_qeq_pb_implicit_derivatives`，设 `JAXPBSA_SLOW=1` 才跑，约 20 分钟；它的检查在探针 `probe_qeq_pb_implicit.json` 里已跑通。之后新增的 `tests/test_v3_coulomb_fast.py`、`tests/test_v3_physics.py` 各单独跑过，各 3 passed。181 CPU，`JAX_PLATFORMS=cpu`，fp64。

## 2. 代码地图

改过的 2.0 文件只有一个：`jaxpbsa/pb/boundary.py`。
- `apbs_solute_center_radius` 改为安全范数（单原子时 NaN 力）；
- `sdh_boundary_values` 里的 `jnp.eye(3)` 跟随输入 dtype。

两处在 fp64 下取值都逐位不变，2.0 边界相关测试 121 passed；2026-12-06 用 M00 同一命令重跑 2.0 全套回归（27 个文件），**258 passed**，702 s（`experiments/2026-12-06_jaxpbsa3_tails/pytest_2_0_regression.log`），与 M00 基线相同。其余都是新增文件。

| 模块 | 职责 |
|---|---|
| `jaxpbsa/engine/system.py`、`units.py`、`result.py` | `System` PyTree；单位换算；`SolveResult`、状态码（含 `UNSTABLE = 5`）、`finite_inputs`/`with_input_check` |
| `jaxpbsa/engine/api.py` | `Grid`、`pb_model`、`Engine`。默认 `SolveConfig(tol=1e-8, use_mg=True)`。方法：`solve`、`energy`（隐式）、`energy_and_forces`（包络，含迭代数）、`energy_and_forces_batch`、`hvp`、`hvp_report`、`energy_grad_report`、`parameter_gradients`、`eggbox_report`、`error_report`、`precision`、`capabilities` |
| `jaxpbsa/engine/particle.py` | `ParticleEngine`、`PolarizationEngine`（M10/M11 的 nm/kJ/mol 封装） |
| `jaxpbsa/functional/discrete.py`、`terms.py`、`model.py`、`surface.py` | 度量与算符契约；能量项（NPB 项对 s_j 可导）；`PBModel`；spl4 稳定求值 |
| `jaxpbsa/functional/lower.py` | `Lowered`：`fields`、`energy`、`residual`、`linearize`、`boundary_values`、`exterior_energy`。另有：`solve`（参考态用 DST）、`with_params`（ε、盐、T、w、离子半径、NPB 浓度可导）、`_blocked_atom_sum`（mdh 边界分块加 checkpoint）、`_sdh_salt`；库仑边界改调 `coulomb_fast.py` |
| `jaxpbsa/functional/coulomb_fast.py` | 库仑边界（κ = 0）的 custom_jvp 闭式导数：`coulomb_sum`（壳层值，与 `_blocked_atom_sum` 逐位相同）、`make_exterior`（盒外场能 W̃）；[原子块, 点] 布局行归约 |
| `jaxpbsa/autodiff/envelope.py`、`implicit.py`、`hvp.py` | `make_energy_force`、`make_energy`、`make_param_grad`；`implicit_solve`、`make_implicit_energy`、`energy_adjoint_report`；`make_hvp(diagnostics=)` |
| `jaxpbsa/response/`、`paths/`、`inverse/` | M12、M13 |
| `jaxpbsa/particle/` | `coulomb_open`、`ewald_reference`、`PME`、`neighbor_pairs`（稠密）、`cell_neighbor_pairs`（单元格）、`cell_gradient`、`Exclusions` |
| `jaxpbsa/polarization/` | `PolModel`（含 `dipole_damping="thole"`）、`PolParams`、`functional`、`solve`/`solve_dense`、`implicit_solve`、`make_energy`、`make_energy_force`、`make_qeq_pb`（包络）、`pb_coupling.make_qeq_pb_implicit`（隐式）、`PeriodicQEq`（`energy_and_forces` 包络、`make_energy` 隐式） |
| `jaxpbsa/diagnostics/radial.py` | 平滑球一维精确参考 `smoothed_sphere_energy`、`kirkwood` |
| `scripts/benchmark_v3.py`、`benchmark_v3_batch.py` | 基准：默认 MG，`--dtype`、`--ref-json`、`--no-mg`；批量显存与吞吐 |

## 3. 用户决定（原话 · 日期）

| 日期 | 原话 | 落实 |
|---|---|---|
| 2026-12-04 | "好了 我们看看 接下来 我设计了 一个 jaxpbsa3.0版本 为了 一个更合理的方法" | 读总稿，对照 2.0 代码 |
| 2026-12-04 | "本来就是 3.0 是2.0 之后的东西啊" | 3.0 在 2.0 之后开始 |
| 2026-12-04 | "但是 对面快做完了你把这个 3.0 细化细化" | 细化稿 |
| 2026-12-04 | "D1 可以 然后 D2 同意 然后 可以 D3 可以 D4 可以" | nm/kJ/mol；`KT_TO_KCAL`；`srfm spl4`；新代码目录 |
| 2026-12-04 | "继续干"、"可以然后继续往下写" | M00、M03/M04 |
| 2026-12-05 | "做"、"继续往下干  2.0已经全部做完了是吧" | M06、M07 |
| 2026-12-05 | "先整理整理commit 草稿们"；"bcc8d36…"、"远端是这个"、"他是昨天的" | 草稿索引；只读核对 git，HEAD = bcc8d36 |
| 2026-12-05 | "可以 然后我们继续往下做"、"继续"、"做" | M08、M05、M09 |
| 2026-12-05 | "p1"、"往下做"、"开干 M10"、"好的开干" | M12、M13、M10、M11 |
| 2026-12-05 | "整体继续做一做" | 整体收口 |
| 2026-12-05 | "可以  修一修 然后跑" | fp32 / OOM 修复、fulda 5090 基准 |
| 2026-12-05 | "继续做一做  还有啥没做完" | 参数梯度；GPU 剖析 → 默认开 MG |
| 2026-12-05 | "可以顺着这个慢慢做" | 未完成清单：egg-box、ErrorReport、Kirkwood、伴随、性能与批量 |
| 2026-12-05 | "做一做" | 第 7 项：更多参数梯度 |
| 2026-12-06 | "可以" | 第 8–9 项：P1 扩展 |
| 2026-12-06 | "你写了state嘛" | 本次重整 STATE |

Claude 自己定、用户可推翻的事项：
- 能量定义 U = ΔJ* − ΔW_out（推翻了原先"J* 作主能量"）。
- spl4 表面按 t 稳定求值。
- P0 不做 GMRES/MINRES；M11 用投影 CG 而不用 MINRES。
- M12 不做低秩压缩。
- P1 顺序。
- PME 用基数 B 样条（p = 6）。
- Mixed 精度不做（Fast32 误差远小于网格误差）。
- `Engine` 默认开 MG；参考态改 DST。
- 不做偶极进 PB、PB 与粒子法 Ewald 分裂。
- 不改默认 h 和 w（egg-box 只提供诊断）。

## 4. 重要发现（容易被误用）

1. **非零 Dirichlet 边界下 ΔJ* 不是物理能量**，所有能量用 U = ΔJ* − ΔW_out。
2. **APBS/2.0 的 spl4 表面有求值噪声**（最高 2.9e-6）。3.0 用稳定写法；和 APBS 对拍仍走 2.0。
3. **原子基下的反应场响应不是低秩**（S4 配体）。
4. **padding 与 sdh**：sdh 的中心是坐标范围中点，Engine 已处理；直接调 `lower()` 时调用者自己负责。
5. **egg-box**：默认 h = 0.05、w = 0.03 nm 下伪力 RMS 约 200 kJ/mol/nm，只适合算能量。力相关的工作先用 `eggbox_report` 实测；伪力要压到 < 10，需要 h ≈ 0.0125 nm。w 是模型参数，加大 w 会让能量变化达 40%。
6. **2.0 `apbs_solute_center_radius` 的 NaN**（已修）：原子与中心重合时 `norm` 导数是 NaN。
7. **3.0 起初默认是 Jacobi**：2.0 `SolveConfig` 默认 `use_mg=False`，3.0 `Engine` 沿用了它，所以 2026-12-05 GPU 剖析之前的 3.0 计时都是 Jacobi。现在默认开 MG。自己传 `SolveConfig` 时要设 `use_mg=True`。
8. **NaN 坐标不会自动传成 NaN**：电荷映射会把它转成整数下标，边界求和里的 max(NaN, ε) 会吞掉它，结果是有限的垃圾值。现在入口显式检查（`finite_inputs`）。
9. **平滑偏差 ≈ a·w + c·w²**：电荷靠近界面时二次项大。和尖锐界面解析值比较时，要么用至少三档 w 外推，要么直接用 `diagnostics.smoothed_sphere_energy` 在同一个 w 下比。
10. JAX 计时必须 `block_until_ready`。

## 5. 未做 / 未确认

- 性能：参考态库仑边界的梯度 2026-12-06 已改为闭式导数（5090 fp32 25.5 → 19.3 ms，2080 Ti 90 → 75 ms）。`profile_v3.py` 在同一进程里串测多个阶段，测出来系统性偏高（改后总时间测出 95 ms，交替对照是 75 ms），原因没查。剩余耗时主要是溶剂态求解（约 30 ms）。
- 3.0 与 2.0 的单帧时间没有同口径比较：2.0 是能量 10.3 ms，3.0 多算了力，表面用 spl4，参考态用库仑边界。
- 小体系 fp32 的峰值显存（1.05 GB）比批大小 2 时还高，像编译或自动调优时的临时分配，没查。
- 伴随状态：极化、PB 联合、任意观测量的伴随不报告（Engine 能量的已报告）。
- 温度：`PBModel` 没有温度字段；线性 PB 有 dE/dT，NPB 没有。
- 周期 QEq 的隐式导数已有（`make_energy`），但只做了电荷（不含偶极）；邻居表在求导时固定。偶极进 PB、PB 与粒子法 Ewald 分裂不做（理由见 P1 扩展计划）。
- 单元格邻居表在小盒子上不比稠密建表快（每向 3 格）；大 N 下的稠密对照没跑（内存太大）。
- QEq + PB 隐式版很慢（一个水分子 HVP 约 8 分钟，含编译）。
- `jax.jvp(jax.grad)` 穿过 2.0 `solve_state_diff` 的情况没测。
- M14–M16（P2）：总稿写明不挡 3.0.0 发布。

## 6. 环境与操作注意

- Python：`/home/ruigengji/miniforge3/envs/openmm_dev/bin/python`（生产环境，只运行）；`JAX_PLATFORMS=cpu`；pytest 加 `-p no:cacheprovider`；**同一时间只开一个测试或探针进程**（NFS）。3.0 全套约 37 分钟。
- 探针输出写到文件，不要接管道。命令里不要出现等待标准输入的 `cat > file`（2026-12-04 空挂 4 h 52 min）。
- zsh 里 `set -- $var` 不会按空格拆分，要按词拆就用 `bash -c`（2026-12-05 一次循环因此没跑起来）。
- 后台脚本里记返回码，要在命令后立即写 `rc=$?`；`echo "$(date) rc=$?"` 里的 `$(date)` 会把 `$?` 重置成 0。
- 181 负载常在 15–40；计时要带负载说明。
- GPU：183（2080 Ti）冒烟；fulda（RTX 5090，`ssh cyanus@192.168.4.199`）正式基准。
- fulda 写的文件在 181 上可能长时间看不到（NFS 目录缓存，超过 30 分钟）。在 181 上 `touch` 该目录可以刷新，或者 ssh 到 fulda 上看。
- git：只读核对过（`git -c safe.directory='*' log/ls-files`），其他 git 操作要先问。

## 7. commit 草稿（都未执行，按顺序；索引 `.commit_drafts/README.md`）

- 1–5：2.0 4.4；6：2.0 5090 证据；7：3.0 设计稿与 M00；8：P0（M01–M09）
- 9：M12；10：M13；11：M10；12：M11
- 13：整体收口；14：GPU 基准与 fp32 / OOM 修复；15：参数梯度与默认 MG；16：egg-box；17：ErrorReport
- 18：Kirkwood；19：伴随状态；20：DST 参考态与批量；21：更多参数梯度；22：P1 扩展；23：小尾巴（周期 QEq 隐式、库仑边界闭式导数）；24：验证补齐（物理测试、2.0 回归、USAGE 订正）；25：1.3.0 发布、论文补实验、fp32 NaN 修复（含 tag v1.3.0）

多份草稿共用的文件（`lower.py`、`api.py`、`envelope.py`、`pb/boundary.py`、`result.py`、`CHANGELOG.md`、`CLAUDE.md`、本文件等），按顺序执行时以当前内容进第一份包含它们的 commit（见索引说明）。

## 8. 下一步（等用户定）

1. M14–M16（P2，总稿写明不挡 3.0.0 发布）：非局域介电、频率响应、CUDA/分布式。
2. 提交草稿 #1–#25（需要用户执行或授权 git）。
3. ~~小尾巴~~（2026-12-06 已做）；~~5090 重测~~（2026-12-06 已做）。
4. 论文与发行（2026-12-06/07 全部做完）：审阅稿 v0.6 的 PENDING 已全部回填，图 1/2/3/5 已画，SI 已合并为 A–K，R-1 回放与归档已完成。论文正文与 SI 的入口是 `docs/ONLINE_MMPBSA_PAPER_DRAFT.md`、`docs/ONLINE_MMPBSA_PAPER_SI_DRAFT.md`，发行物与归档在 `experiments/2026-12-07_paper_r1/`。等用户处理的事项：
   - 审阅正文与 SI，包括 §2.6 关于 a6 接触态的那句。它只在副本中位数层面成立，原文没改。
   - ~~是否继续追复合物界面曲率~~：用户 2026-12-07 "要走这条路，  可以这么干"，已用可微 focusing 做完（见 §1 "可微 focusing" 行）。
   - tag `v1.3.0` 和推送（git）；tar.gz 和 wheel 是否入库或公开存档。
