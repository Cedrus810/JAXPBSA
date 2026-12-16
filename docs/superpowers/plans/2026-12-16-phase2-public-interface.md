# 第二阶段：统一公开接口 施工计划（2026-12-16）

> **执行方式：** 本窗口内联执行（superpowers:executing-plans），每项先写失败测试再改代码；账本 `experiments/2026-12-16_phase2/ledger.md`。

**来源：** 用户 2026-12-16 贴来的审查与拍板建议（原文要点）：
"Neumann 加显式背景，周期加可选有限尺寸修正，第二阶段立即启动。"；
"Neumann 带电溶质：默认严格拒绝，增加显式可选的均匀中和背景"；
"周期带电 O(1/L) 修正：做，作为独立可微修正模块，默认关闭"；
"MOLINK 我建议进入公开接口，作为可选后端，不增加核心安装依赖"；"版本号建议 1.4.0，保留预印本使用的 1.3.0 发行快照"。
总路线 `docs/superpowers/plans/2026-12-16-jaxpbsa-roadmap-after-preprint.md` 第二阶段按本文件调整后的顺序执行。

**Spec：** `JAXPBSA_3.0_DESIGN.md`、`docs/JAXPBSA_3_0_DESIGN_DETAIL.md` §13、§20；第一阶段账本 `experiments/2026-12-16_phase1/ledger.md`。

## Global Constraints

- 公开 API 单位 nm、kJ/mol、e；内部 Å、kcal/mol；kT 沿用 `KT_TO_KCAL`（D1）。
- 默认值不变：现有 Dirichlet 族模型的数值与 `model_id` 逐位不变（新增字段只在非默认时进 id）。
- 不把库里已有的容错（MAX_ITER 时仍返回近似结果）改成报错；新增的拒绝只针对数学上无定义的问题。
- 容差取实测 × 10 或规格值，不比实测噪声紧。
- git 由用户执行；改动写 commit 草稿。

## 调整后的顺序

| 序 | 内容 | 验收 |
|---|---|---|
| 2.0 | 第一阶段遗留与边界约定（下列 T0.1–T0.8） | 每项失败测试转通过；3.0 全套 + 2.0 回归 |
| 2.1 | 统一状态、单位、精度、能力声明、缓存失效 | 每个公开方法一条单位测试；改参数后结果更新 |
| 2.2 | `Engine.focus()`；能量定义单独声明（focusing 为分区 ½ρᵀφ，主 Engine 为 U = ΔJ* − ΔW_out），结果字段 `energy_definition` | 细层 = 粗层退化测试；S4 斜率复现 `experiments/2026-12-08_focus_p1/` |
| 2.3 | `Engine.binding_energy()`，`grid_policy ∈ {"shared_cr", "shared_all", "independent"}`；`shared_cr` 复现 `experiments/2026-12-13_inverse_design/run_bd.py`（C/R 共网格、L 独立）；多网格放置评价接口 | `shared_cr` 对 run_bd 逐位；三态状态分别返回 |
| 2.4 | `Engine.pbsa()` 与平滑 SASA 进库 | w → 0 趋硬 SASA；梯度对差分 |
| 2.5 | `Engine.finite_size_report()`：FS1（立方盒、均匀介质、无盐、解析 Wigner/Madelung），默认 `finite_size_correction="none"` | ≥ 4 档盒长，固定 h 与相位；原始能量的 1/L 依赖、修正后领先项消失；对开放边界参考；电荷 / 晶胞梯度对差分；中性体系修正为零；不支持组合拒绝 |
| 2.6 | `Engine.response()`、电荷优化、参数反演薄封装（含多放置评价） | 能力矩阵如实；未实现组合构建时报错 |
| 2.7 | `Engine.as_openmm_force()`，后端 python / molink（可选依赖；molink 多全局导出问题单列） | 与 `experiments/2026-12-15_pbcv_speed/` 两臂一致 |
| 2.8 | 1.4.0 wheel、干净环境安装、全套回归、论文重放；1.3.0 快照保留 | 重放与源树一致（≤ 舍入） |

2.1–2.8 各自开工前在本文件追加逐步任务（文件、接口、测试、预期），再执行。

## 2.0 任务

| # | 优先 | 内容 | 失败测试（先写） | 改动 |
|---|---|---|---|---|
| T0.1 | P0 | `Engine.energy()` 丢弃求解状态 | Neumann、+1e、0.15 M：`energy()` 为 NaN、`energy_report()` 给出 (0, 8) 与 valid=False；周期 uniform 有限 | 硬失败（NONFINITE、BREAKDOWN、INVALID_MODEL、CONSTRAINT_FAILURE）时值与梯度为 NaN（乘法式，梯度同为 NaN）；MAX_ITER 保留近似值（原有容错），由新 `energy_report()` 报状态 |
| T0.2 | P0 | 周期 / Neumann fp32 预条件把数组升为 fp64，while_loop 报 TypeError | Engine fp32 周期、Neumann 的 `energy_and_forces` 能跑，与 fp64 差 ≤ 实测 × 10 | `fft_preconditioner` 输出转回输入 dtype |
| T0.3 | P0 | `parameter_gradients` 输出有限性漏检 dE/d盐、dE/dT（线性盐）、dE/d离子浓度（NPB） | 抽出 `_param_outputs_ok(o, model)`，注入 NaN 时线性盐模型判 False、无盐模型判 True | 按模型选择需检查的键 |
| T0.4 | P0 | `energy_grad_report.adjoint_valid` 不查前向状态与修正项有限性；`make_energy_force.grad_valid` 不含输出有限性 | Neumann 带电：`adjoint_valid` 为 False | 两处补上 |
| T0.5 | P1 | Neumann 显式均匀背景；`background="auto"`（周期 → uniform，Neumann → none）；`model_id` 含背景 | Neumann + uniform 带电：两态收敛、能量有限、力对差分、dE/dq 对差分；auto 解析；`model_id` 周期 / Neumann 含 bg，Dirichlet 不变 | 背景按控制体积权重：b ← b − (Σ w b / Σ w)，再乘 w（Σ w b_eff = 0）；只作用于无盐（奇异）态，与周期现行一致 |
| T0.6 | P1 | fp32 相容阈值 1e-10 | 中性体系 fp32 周期 / Neumann 不误报 CONSTRAINT_FAILURE | 阈值按 dtype：实测 fp32 中性偏差 × 10 与 fp64 现值取大 |
| T0.7 | P1 | `pb_compute_guarded` 复用键只看 cvf | 换 name / context 后重建守卫 | 键改为 (cvf, name, policy) |
| T0.8 | P1 | USAGE 前半写周期 PB 不支持；NPB 的 dE/dT 仍缺（记入功能清单） | — | 文档同步 |

## 2.1 任务（2026-12-16 追加）

| # | 内容 | 失败测试（先写，`tests/test_v3_phase2_interface.py`） | 改动 |
|---|---|---|---|
| T1.1 | 缓存失效：Engine 的 model / grid / solver / dtype / reference_boundary 改为只读；`Engine.replace(**changes)` 返回全新 Engine（lowered、jit 缓存全部重建） | 赋值 `eng.model = …` 抛 AttributeError；`eng.replace(model=ε_in 改)` 的能量与新建 Engine 逐位相同、与原 Engine 不同 | `engine/api.py` |
| T1.2 | 单位元数据：`OUTPUT_UNITS`（输出键 → 单位）；`Engine.units(method)` | 对每个返回 dict 的公开方法，数值输出键都在 `OUTPUT_UNITS` 中 | `engine/units.py`、`engine/api.py` |
| T1.3 | 统一有效性字段：所有报告型方法返回 `valid`、`failure_status`、`failure_stage`（旧键保留） | observable_grad、hvp_report、energy_grad_report、parameter_gradients、energy_and_forces、energy_report 都含三键；Neumann 带电时 valid=False、阶段 FORWARD_REFERENCE | `engine/api.py` |
| T1.4 | 精度贯通：fp32 Engine 的所有公开方法输出为 fp32（不被 fp64 常量提升） | sdh 与 periodic 两种边界，逐方法检查浮点输出 dtype | 按测试暴露的位置修 |
| T1.5 | 能力声明：`capabilities()` 增加 `boundary`、`background`、`temperature_K`、以及后续接口（focus、binding、pbsa、finite_size、openmm）的实现标志，未实现的为 False 且调用时报 `NotImplementedError` 风格的清楚错误 | 键齐全；值与模型一致 | `engine/api.py` |

## 2.8 发行与重放（2026-12-16 追加）

不需要用户拍板、本窗口直接做：版本号 1.4.0（pyproject、`__init__`）；最终代码全套回归（181 CPU，3.0 全套 + 2.0 回归）；
wheel / sdist（同 1.3.0：源码快照里 `pip wheel . --no-deps --no-build-isolation --no-index`，不装任何东西）；
wheel 解包后 `python -I` 隔离导入冒烟（CPU，含 2.1–2.7 新接口）。1.3.0 产物与 tag 不动。

GPU 重放（> 5 分钟、GPU：给计划表，等用户"跑"）：

| # | 内容 | 节点 | 资源 | 预计 | 续跑 | 输出 |
|---|---|---|---|---|---|---|
| R1 | 12-07 R-1 回放的 6 步（S4 APBS 对拍、多步长差分、网格×相位、HVP、a6 三帧、画图），换 1.4.0 wheel | 181 | 2080 Ti ×1 | ~30 min（12-07 在 183 2080 Ti 上 29 min） | 按步（progress.log） | `experiments/2026-12-16_release_1.4.0/replay_181/` |
| R2 | Table 8 网格对照（12-16，3 体系 × 4 放置）经 wheel 重放 + `binding_energy(grid_policy="shared_cr")` 对拍 | 181 | 2080 Ti ×1 | ~30 min（a6 fine 分进程） | 按体系 | 同上 `table8/` |
| R3 | S4 focusing：`Engine.focus` 对 12-08 P1（h_f 0.25 Å，8 相位） | 181 | 2080 Ti ×1 | ~3 min（3090 上 54 s + 7 × 1 s） | 按相位 | 同上 `focus/` |
| R4 | CLN025 PBSA-CV 单帧：`Engine.pbsa` / `cv_function` 对 12-12 decomp | 181 | 2080 Ti ×1 | ~2 min | — | 同上 `cln025/` |
| R5 | molink：`export_for_molink` → export → jaxc → JaxForce 2000 步，对 PythonForce（`as_openmm_force`） | 181（molink 运行环境在 181 未验证；失败即报，不换机） | 2080 Ti ×1 | ~15 min（12-15 在 183 上：编译 36 s，两臂各 2000 步） | — | 同上 `molink/` |
