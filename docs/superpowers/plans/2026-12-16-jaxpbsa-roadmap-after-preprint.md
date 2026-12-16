# JAXPBSA 预印本之后的总施工计划（六阶段）

> **For agentic workers:** 本文件是总计划（阶段、任务、文件、接口、验收）。每个阶段开工前另写逐步施工计划（TDD 步骤、代码），第一阶段的已写好：`docs/superpowers/plans/2026-12-16-phase1-numerical-reliability.md`。REQUIRED SUB-SKILL（执行逐步计划时）：superpowers:subagent-driven-development 或 superpowers:executing-plans。

**Goal:** 把 JAXPBSA 3.0 从"各模块数学上可用"做成统一、可靠、外部用户可直接使用的可微静电平台，顺序：数值可靠性 → 统一公开接口 → B+D（反演与静电设计）→ 极化 → MD 集成 → M14–M16。

**Architecture:** 所有新能力落在 3.0 的四层上（`functional/` 离散泛函与 lowering、`autodiff/` 隐式微分、`engine/` 公开接口与状态、研究模块 `inverse/` `polarization/` `response/` `particle/`）。2.0 的 `pb/`、`apbs/` 函数与默认值不动（总稿 D4、STATE §3）；1.0 在线 MM/PBSA 不动。每阶段结束时：代码、测试、文档、可复现数据同时具备（总稿 §17 末段）。

**Tech Stack:** Python 3.12，JAX 0.10.2（openmm_dev，生产环境只读），NumPy、SciPy；OpenMM 8.5.2；molink（另一仓库，只用不改，改动由用户定）。

**Spec:** `JAXPBSA_3.0_DESIGN.md`（总稿）、`docs/JAXPBSA_3_0_DESIGN_DETAIL.md`（细化稿）、`docs/JAXPBSA_CLOSEOUT_20261216.md` §B（2026-12-16 收尾与开发顺序）、`docs/JAXPBSA_3_0_STATE.md`（现状）。

用户原话（2026-12-16）："你闲在这里干嘛 数值可靠性 → 统一公开接口 → B+D → 极化 → MD 集成 → M14–M16  我们 难道 不需要准备继续干 写详细施工计划吗"。

## Global Constraints

- 公开 API 单位 nm / e / kJ/mol / K；离子浓度参数名带 `_molar` 或 `_M`（总稿 §13.2，D1）。
- 能量定义 U = ΔJ* − ΔW_out（STATE §4 第 1 条）；周期与 Neumann 边界下 ΔW_out ≡ 0。
- 失败不抛异常：返回状态码与 `grad_valid=False`；strict 由调用者显式 `raise_if_failed`（`engine/result.py` 文件头；全局规则"不加拦运行的门"）。
- 2.0 函数、默认值与 APBS 对拍路径不改；3.0 新写法放 `functional/` 等 3.0 目录（D4）。改 3.0 已有函数时，fp64 下与改前的相对差要 ≤ 1e-14 并写进 CHANGELOG（12-06 库仑闭式导数、12-15 sdh 逐元素缩并的先例）。
- 容差不比实测噪声紧：每个新阈值写明依据（实测、设计稿、解析界）；没有依据就不设。
- 测试：181 CPU，`JAX_PLATFORMS=cpu /home/ruigengji/miniforge3/envs/openmm_dev/bin/python -m pytest -q -p no:cacheprovider`，同一时间只跑一个测试进程（NFS）；GPU 核对在 181 的 2080 Ti（用户 2026-12-16："181 跑 别他妈183"）；5090/4090 只跑有决策后果的实验，提交前说明决定什么。
- 不改生产环境（openmm_dev 等）；不改 molink 仓库（只用其导出工具与 JaxForce）。
- 每个阶段收尾：3.0 全套测试 + 2.0 回归（27 文件 258 passed 基线）各跑一次，日志进实验目录；STATE 与 CHANGELOG 同步；commit 草稿写进 `.commit_drafts/`（git 由用户执行）。

## Review Focus

1. **非有限值出现在输出而不是输入**（CLN025 v1：s 有限、坐标有限、status 0，但梯度全为 inf）：期望 `grad_valid=False`、状态 NONFINITE、失败阶段指到"输出"，调用方不会把这步的力送入积分器。归第一阶段任务 2、6。
2. **带净电荷的周期 Poisson 体系**（无盐，算符奇异）：期望按中和背景约定求解并在结果里写明约定，或在不允许背景时返回 INVALID_MODEL，绝不静默给出依赖规范的能量。归第一阶段任务 9。
3. **批量里混入一个坏样本**（NaN 坐标或不收敛）：期望其余样本的能量、力与单独计算一致，坏样本单独标记。归第一阶段任务 3。
4. **T ≠ 298.15 K**：无盐 Born 能（kJ/mol）应与温度无关；有盐时 κ 随 T 变化。不能只改 κ 不改 Bjerrum 长度与 kT 换算。归第一阶段任务 7。
5. **网格放置改变优化结论**（12-16 Table 8 对照：同一 δq 在半格平移上收益由 −9.05 变 +0.17）：反演与设计的目标函数必须能对多种网格放置取平均，并在未参与优化的放置上评估。归第三阶段任务 D1、B1。

---

## 第一阶段：数值可靠性（逐步计划已写：`2026-12-16-phase1-numerical-reliability.md`）

对应收尾计划 §B 第 1、3 行与总稿 §6、§6.4、§7.3、§16.1–16.2。12 个任务：

| # | 任务 | 主要文件 | 验收 |
|---|---|---|---|
| 1 | 状态契约补全：BREAKDOWN / INVALID_MODEL / CONSTRAINT_FAILURE；失败阶段码；`constraint_violation`、`gauge_error` 字段 | `engine/result.py` | 单元测试：码值唯一、`combine_status` 取第一个失败、旧码值不变 |
| 2 | Engine 输出有限性与失败阶段 | `engine/api.py` | 注入 inf 能量 → `grad_valid=False`、stage=OUTPUT；max_iter=1 → MAX_ITER、stage=FORWARD_SOLVENT |
| 3 | 批量失败隔离 | `engine/api.py`（只加测试，必要时修） | B=3，第 2 个样本 NaN：其余两样本与单独计算 fp64 差 ≤ 1e-12，坏样本 NONFINITE |
| 4 | 任意观测量的伴随报告 `Engine.observable_grad` | `engine/api.py`、`autodiff/implicit.py` | 对 `jax.grad` 穿隐式解与中心差分一致；返回伴随状态、残差 |
| 5 | 极化伴随报告 | `polarization/report.py`（新） | QEq 小体系：伴随梯度对稠密解 ≤ 1e-8；不稳定体系报 UNSTABLE |
| 6 | MD 回调失败策略 `GuardedEvaluator` | `jaxpbsa/md/guard.py`（新） | 注入失败：hold 策略返回上一有效值并计数；zero 策略返回零力；raise 策略抛异常；有效调用计数正确 |
| 7 | 温度参数化 `PBModel.temperature_K` | `functional/model.py`、`functional/lower.py`、`constants.py` | T=298.15 逐位不变；无盐 Born 能与 T 无关（≤ 1e-12 相对）；LPB dE/dT 对差分；NPB 温度响应对差分 |
| 8 | 预条件接口下沉到 Lowered | `functional/lower.py`、`autodiff/implicit.py` | Dirichlet 路径逐位不变（现有测试全过） |
| 9 | 周期 Poisson：周期场构建、周期算符、FFT 预条件 PCG、零模与规范、中和背景 | `functional/periodic.py`（新）、`functional/model.py` | 制造解观测阶 ≥ 1.8；平移一个晶格矢量逐位不变；中性体系规范无关；带电体系按背景约定、`gauge_error` ≤ 1e-12 |
| 10 | 周期 LPB / NPB | `functional/periodic.py` | 有盐算符非奇异时不做投影；弱场 NPB → LPB；充电积分与泛函差一致 |
| 11 | 规范化 Neumann | `functional/periodic.py`（同一文件，"无壳层"算符族） | 无盐 + 净电荷 → CONSTRAINT_FAILURE；中性 → 规范固定后收敛；有盐非奇异；制造解观测阶 ≥ 1.8 |
| 12 | 周期 / Neumann 贯通能量、力、参数导数、HVP + 阶段收尾 | `autodiff/*`、`engine/api.py`、文档 | 力、HVP 对差分（总稿 §16.2 门槛）；3.0 全套 + 2.0 回归；USAGE、STATE、CHANGELOG |

**需要用户拍板（开工前问）：** 带净电荷周期 Poisson 的约定。建议：均匀中和背景（与粒子 Ewald 模块 `particle/` 同一约定），结果里写明 `background="uniform"`；反应场差 ΔJ* 在溶剂态与参考态用同一背景。

---

## 第二阶段：统一公开接口

对应收尾计划 §B 第 2 行、总稿 §13、§20。依赖第一阶段的状态契约与边界族。

| # | 任务 | 主要文件 | 验收 |
|---|---|---|---|
| 2.1 | `Engine.focus(system, region)`：把 `functional/focus.py` 的两层网格接进公开接口（单位、状态、批量） | `engine/api.py`、`engine/focus.py`（新） | 细层 = 粗层时与单网格逐位相同（现有 `test_v3_focus.py` 的退化测试移到公开接口）；S4 focusing 斜率复现 `experiments/2026-12-08_focus_p1/` |
| 2.2 | `Engine.binding_energy(complex, receptor, ligand)`：C/R/L 同网格同帧能量与导数（MM/PBSA 约定） | `engine/binding.py`（新） | 对 `run_bd.py` 的三态写法逐位一致；网格共用；状态按三态分别返回 |
| 2.3 | PBSA 组合：平滑 SASA（`experiments/2026-12-12_cln025_pbsa/pbsa_cv.py` 的 `smooth_area`）进库 `jaxpbsa/sa/smooth.py`，`Engine.pbsa(system, gamma, beta)` | `sa/smooth.py`（新）、`engine/api.py` | w → 0 趋近硬 SASA（CLN025 实测 −4%@w 0.1 已有）；梯度对差分；fp32/fp64 差（实测 2.5e-6 kJ/mol） |
| 2.4 | `Engine.response(system)`、`Engine.optimize_charges(system, constraints, objective)`、`Engine.fit_parameters(dataset)` 的薄封装（实现分别在 `response/`、`inverse/`，第三阶段补全） | `engine/api.py` | 能力矩阵如实声明；未实现组合在构建时报错（总稿 §13.1） |
| 2.5 | `Engine.as_openmm_force(system, cv=..., backend="python"|"molink")`：PythonForce 与 molink JaxForce 两种后端，统一单位与失败策略（第一阶段任务 6） | `md/openmm.py`（新） | 与 `experiments/2026-12-15_pbcv_speed/run_molink.py` 的两臂结果一致（力相对差 3.9e-6 量级） |
| 2.6 | 统一：单位元数据、精度报告、批处理、能力声明、缓存失效（参数改变时重建 lowered 对象） | `engine/*` | 每个公开方法一条单位测试；改 ε_in 后结果更新（缓存失效测试） |
| 2.7 | 发行：新 wheel，干净环境只装 wheel 重放 S4、a6、Table 8（含 12-16 网格对照）、CLN025 PBSA-CV 单帧 | `pyproject.toml`、`experiments/<日期>_release/` | 重放结果与源树一致（≤ 舍入）；旧 1.3.0 wheel 与 tag 保留；版本号由用户定 |

**需要用户拍板：** 新版本号；molink 后端是否进公开接口（依赖 molink 的 G ≥ 2 donate bug，`molink/jaxmlp/export.py:284`，是否改由用户定）。

---

## 第三阶段：B + D（反演与静电设计）

对应收尾计划 §B 第 4 行、总稿 §11、§12、M12/M13。依赖第二阶段 2.2（三态结合能）。

**D：静电设计**

| # | 任务 | 文件 | 验收 |
|---|---|---|---|
| D1 | 多放置平均目标：`objective = mean_k E(q; grid placement k)`，评估在未参与优化的放置上（12-16 Table 8 对照的直接结论） | `inverse/design.py`（新） | S4：在 4 个优化放置上平均优化，在另外 4 个放置上评估，报告收益均值 ± SD；对照单放置优化（−9.05 → 留出放置 −4.41~+0.17） |
| D2 | 电荷约束：等价原子同参（按拓扑对称类）、官能团电荷守恒、逐原子限幅（盒约束）、总电荷 | `inverse/params.py` 扩展 | 约束残差 ≤ 1e-12；投影梯度对差分 |
| D3 | 多构象联合与鲁棒优化（帧平均、最坏情况 soft-max） | `inverse/design.py` | a6：按副本留出（rep 1–3 优化，4–6 评估） |
| D4 | 电荷与半径联合优化 | `inverse/design.py` | 半径正值参数化；对差分 |
| D5 | 真实化学替换：R1 管线进库（原子映射、电荷开关路径、两端帧），在统一 PB 模型下分开电荷、腔体、构象三项 | `inverse/substitution.py`（新）；数据 `experiments/2026-12-15_r1_substitution/` | B1（BRD4-6→8）：同帧、同表面、同网格三项分解之和等于直接差（≤ 网格相位 SD）；再做 H1、B2、H2 |

**B：参数反演**

| # | 任务 | 文件 | 验收 |
|---|---|---|---|
| B1 | 跨分子共享参数拟合（元素半径、ε_in、离子半径），多放置平均 | `inverse/fit.py`（新） | 合成数据恢复（已知参数 → 生成 → 拟合，误差 ≤ 优化容差）；不可辨识反例报秩亏 |
| B2 | 电势、介电、极化率、响应矩阵损失 | `inverse/losses.py` 扩展 | 每种损失对差分 |
| B3 | 矩阵自由 Gauss–Newton HVP、敏感度 SVD、可辨识性报告 | `inverse/gauss_newton.py`（新） | 小体系对稠密 Jᵀ J ≤ 1e-10 |
| B4 | 正则化、可恢复优化状态（检查点） | `inverse/fit.py` | 中断后续跑结果一致 |
| B5 | CLN025 B2 收敛问题：常数偏移基线（同数据只拟一个常数）、去偏误差与能隙 | `experiments/<日期>_b2_calib/` | 先报告"只拟常数"的留出 RMSE，再报告半径拟合相对它的改进 |
| B6 | FreeSolv 真实实验数据（水合自由能）校准：按分子留出 | `experiments/<日期>_freesolv/` | 数据许可与下载入口记录；按分子拆分；报告留出 MAE 与基线 |

**需要用户拍板：** FreeSolv 是否立题（收尾计划 §C 说"各自立题"）；D5 先做到 B1 一对还是四对。

---

## 第四阶段：可微极化静电

对应收尾计划 §B 第 5 行、总稿 §8、M10/M11。依赖第一阶段任务 5（极化伴随报告）。

| # | 任务 | 文件 | 验收 |
|---|---|---|---|
| 4.1 | QEq + PB 完整隐式响应（现为包络 + 很慢的隐式版）：联合 KKT 块算符、矩阵自由 HVP | `polarization/pb_coupling.py` | 稠密 KKT 参考 ≤ 1e-8；水分子 HVP 耗时从约 8 min 降到可测（记录） |
| 4.2 | 联合响应状态：互易性检查、稳定 / 失稳例、组电荷守恒 | `polarization/report.py` | 失稳例报 UNSTABLE；互易性 ≤ 1e-10 |
| 4.3 | 周期极化响应：周期 QEq 的偶极、邻居表失效条件 | `polarization/periodic.py` | 晶胞导数对差分；邻居表越界时报状态而不是静默 |
| 4.4 | 自洽电荷与固定电荷模型比较（S4、a6 帧） | `experiments/<日期>_pol_compare/` | 报告两种模型的 ΔU_RF 与力差 |
| 4.5 | 扩围（需先定约定）：偶极进 PB、PB/Ewald 分裂 | 设计稿补节 | 写出物理能量与重复计数约定，用户确认后再实现 |

**需要用户拍板：** 4.5 的能量约定（此前 STATE §3 定为不做）。

---

## 第五阶段：PB 进入 MD

对应收尾计划 §B 第 6 行。依赖第一阶段任务 6、第二阶段 2.5。

| # | 任务 | 文件 | 验收 |
|---|---|---|---|
| 5.1 | molink 正式适配器（从 `experiments/2026-12-15_pbcv_speed/molink_pbsa.py` 进库），多全局参数（依赖 molink bug 修复或在适配器侧打包） | `md/molink.py`（新） | 与 PythonForce 同帧能量、力一致；`.pjrt` 按卡重编（2080 Ti / 5080 / 5090 各一次） |
| 5.2 | 失败策略在 molink 路径的等价实现（导出函数返回有效标志，模块侧 hold） | `md/molink.py` | 注入失败与第一阶段任务 6 同一行为 |
| 5.3 | MTS 更新频率验证：n = 1/5/10 配对多副本，积分误差与采样分布 | `experiments/<日期>_mts/` | 固定设备；能量漂移、U_RF 分布、RMSD 分布配对比较；报告可用 n |
| 5.4 | 可微 PB 在线评分（C/R/L 全量，在线） | `online` 新入口（1.0 不动） | 同帧与离线结果一致；耗时占比 |
| 5.5 | PB/PBSA 偏置动力学 + 只偏置几何的 umbrella 对照（收尾计划 §C） | `experiments/<日期>_umbrella/` | 同设备配对；计划表给用户 |
| 5.6 | 自由能重加权接口（总稿 §12：dF/dλ、方差项） | `paths/reweight.py`（新） | 解析模型（谐振子）对照 |
| 5.7 | 长轨迹稳定性与恢复（checkpoint、续跑、跨 GPU） | `md/` | 续跑轨迹逐步一致（同设备、确定性力） |

---

## 第六阶段：M14–M16 与 2.0/APBS 兼容补全

| # | 任务 | 验收 |
|---|---|---|
| 6.1 | M14 非局域介电、各向异性 / 张量介电、形状优化 | 局域极限、正定性、界面条件（总稿 §17） |
| 6.2 | M15 频率依赖介电、动态响应、非平衡溶剂化 | 因果性、被动性、静态极限 |
| 6.3 | M16 CUDA/FFI、分布式、非均匀网格、AMR | 参考等价、AD、显存、强弱扩展；原生 CUDA 在 2026-12-04 被用户挂起，开工前再问 |
| 6.4 | 2.0/APBS：mg-auto 分区、NPBE 力与分项、spl0/3、膜、mg-para、格式与地图、批量显存、零半径、Newton 停滞（`docs/JAXPBSA_2_0_STATE.md` §7） | 每个支持组合对固定 APBS 快照逐项比较；不支持组合明确诊断 |

每个子项开工前写各自的设计补节与逐步计划；不阻塞前五阶段。

---

## 阶段间依赖

第一阶段（状态契约、边界族、温度）→ 第二阶段（公开接口用这些契约）→ 第三阶段（D1/B1 用 2.2 三态与多放置）与第四阶段（用任务 5 的伴随报告）可并行 → 第五阶段（用 2.5 与任务 6）→ 第六阶段（独立推进）。

## 自查（对照 Spec）

- 收尾计划 §B 第 1–8 行：1 → 第一阶段任务 1–6；2 → 第二阶段；3 → 第一阶段任务 7–12；4 → 第三阶段；5 → 第四阶段；6 → 第五阶段；7 → 6.4；8 → 6.1–6.3。
- 总稿 §6（Dirichlet/周期/规范化 Neumann）→ 第一阶段任务 9–11；§6.4 状态码 → 任务 1；§7.3 伴随残差 → 任务 4、5；§11 → 第三阶段 B；§12 → 5.6；§13 → 第二阶段；§16.1 周期中性/带电体系 → 任务 9；§16.2 失败注入 → 任务 2、3、6。
- 收尾计划 §C 研究线：CLN025 → 5.3、5.5；BRD4 6→8 → D5；a6 电荷优化按副本留出 → D3。
