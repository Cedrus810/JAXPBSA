# JAXPBSA 2.0 施工状态

2026-12-03 · 交接与现状入口。数字以各证据文件为准，本文件只汇总。用户 2026-12-03 原话："好了 你写state文档 我要 压缩上下文了"；之后 "好了我们继续"（3.10 第二项门控）、"可以 但是标一下"（dense 设为默认、CUDA 尾部不做）。

## 必读（开工前全部读完）

1. `docs/JAXPBSA_2_0_DESIGN.md`：设计稿
2. `docs/JAXPBSA_2_0_APBS_FEATURES.md`：APBS 功能附录
3. `docs/superpowers/plans/2026-12-01-jaxpbsa-2-0.md`：总施工计划（Phase 1–4）
4. `docs/superpowers/plans/2026-12-02-jaxpbsa-2-0-srfm-mol.md`、`2026-12-02-jaxpbsa-2-0-salt.md`：3.2、3.4 细化计划
5. `docs/superpowers/plans/2026-12-02-jaxpbsa-2-0-phase3-rest.md`：后续施工计划（3.6 起）
5b. `docs/superpowers/plans/2026-12-03-jaxpbsa-2-0-srfm-spline.md`：4.4 `srfm spl2/spl4` 细化计划（已完成）
5c. `docs/superpowers/plans/2026-12-03-jaxpbsa-2-0-calcforce.md`：4.4 `calcforce` 对拍细化计划（2026-12-04 已完成）
5d. `docs/superpowers/plans/2026-12-04-jaxpbsa-2-0-npbe.md`：4.4 `npbe` 细化计划（2026-12-04 已完成）
5e. `docs/superpowers/plans/2026-12-04-jaxpbsa-2-0-derived-fields.md`：4.4 派生场细化计划（2026-12-04 已完成）
5f. `docs/superpowers/plans/2026-12-04-jaxpbsa-2-0-apolar.md`：4.4 APOLAR 细化计划（E1–E3 完成）
5a. `docs/JAXPBSA_2_0_DESIGN_3_9_TO_4.md`：3.9 批处理、3.10 profiling/CUDA、Phase 4 的设计与实施记录；**§2.5 是网格转移原语经两轮审查后的决定与数值契约，§3 是 Phase 4.1 固定离散场伴随**
6. `experiments/2026-12-01_jaxpbsa2_phase1/ledger.md`：逐任务进度、全部 Ruling 与误操作记录
7. `experiments/2026-12-01_jaxpbsa2_phase1/README.md`：Phase 1 证据
8. `experiments/2026-12-01_jaxpbsa2_apbs_compare/README.md`：APBS 对拍 §1–§11.2
8a. `experiments/2026-12-02_jaxpbsa2_batch/README.md`：3.9 批处理（含 12-03 验收修复）
8b. `experiments/2026-12-03_jaxpbsa2_profile/README.md`：3.10 第一次 profiling、审查后更正、延拓门控
8c. `experiments/2026-12-03_jaxpbsa2_profile_after_prolong/README.md`：采用无散射延拓后的重新 profiling 与下一项选择
8d. `experiments/2026-12-03_jaxpbsa2_dense_coarse/README.md`：第二项门控（纯 JAX 稠密粗层尾部，设计稿 §2.7）
8e. `experiments/2026-12-03_jaxpbsa2_frozen_problems/README.md`、`experiments/2026-12-03_jaxpbsa2_preconditioners/README.md`：Phase 4.3 冻结问题集与 Jacobi/MG/Chebyshev/DST CPU 基准（设计稿 §5）
9. `~/.claude/CLAUDE.md`、项目 `CLAUDE.md`

## 1. 现状

| 阶段 / 任务 | 状态 | 关键结果 | 证据 |
|---|---|---|---|
| Phase 1 单态 PB 核心（Task 1–7） | ✅ | `make_frame_solver` 改调 `single_state`/`assemble`/`observables`；9 个 CPU fp64 对照算例 rtol 1e-8、迭代数相同；S4 CPU fp32 前后逐位相同（ΔG_PB 852.2305105484191）；在线测试前后 31 passed；制造解收敛比 4.01/4.00；相关测试 74 passed | Phase 1 README |
| Phase 2 APBS 兼容层与对拍（Task 8–15） | ✅ | PQR、OpenDX、旧格式输入解析、`python -m jaxpbsa.apbs`；固定离散场下除源项常数比 1.0004977 外场误差 4e-7–6e-7；相关测试 24 passed | 对拍 README §1–§4 |
| 3.1 `mg-dummy` | ✅ | 只构图不求解；图与求解所用图逐元素相同 | ledger |
| 3.2 APBS 一致的 `srfm mol` | ✅ | `apbs/surface_mol.py`；三算例面介电逐面 0 不同（823,875/823,875/2,738,019 面）；APBS 输入的 `srfm mol` 已改用此图 | 对拍 README §5 |
| 3.3 `srfm smol` | ✅ | 九点调和平滑与 C 循环逐位相等；与 APBS 面介电最大相对差 3.2e-7（DX 精度） | 对拍 README §6 |
| 3.4 线性盐 | ✅ | κ̄² = ε_w κ² × APBS 可及度；面介电与可及度逐点 0 不同；APBS 常数重解场误差 ≤ 7.4e-7 | 对拍 README §7 |
| 3.5 `bcfl sdh` / `mdh` | ✅ | `pb/boundary.py`（含偶极、无迹四极）；12 个算例壳层差 ≤ 3.5e-6、场误差 ≤ 7.6e-7；`operator.py` 与重构前逐字节相同 | 对拍 README §8 |
| 3.6 `mg-auto` / `bcfl map` | ✅（含审查修复） | `pb/focus.py`：层网格、三线性壳层、分区能量。审查修复后（各层收敛、平移重查、盒面原子、APBS 常数）8 个算例（含第一层 `sdh`、0.15 M 盐）场误差 ≤ 8.6e-7、残差 ≤ 2.2e-6、能量差 ≤ 9.0e-4 kT | 对拍 README §9、§9.1 |
| 3.7 `chgm spl2` / `spl4` | ✅ | `charges.assign_density_bspline` 与 C 参考逐位相等；三算例电荷图差 ≤ 4.9e-7、场误差 ≤ 7.4e-7、能量差 ≤ 0.0051 kT；相关测试 42 passed | 对拍 README §10 |
| 3.8 `write atompot` / 能量分量 / `PRINT` | ✅（含 2026-12-03 验收修复：有盐时 mobile 能量） | `Vgrid_value` 参考逐位相等；ion/dipole/s4lig 溶剂化能差 ≤ 8.8e-9 kT，`atompot` 文件逐值一致；相关测试 53 passed；验收修复后有盐 mobile 与 APBS 一致（6 位日志精度内） | 对拍 README §11、§11.2 |
| 3.9 批处理入口 | ✅（含 2026-12-03 验收修复：恢复公共原点平移） | `pb/batch.py` 按形状/h/dtype/容量分组；padding 与零电荷原子分开；验收修复后同组不同原点平移到公共原点、一次编译；与逐个求解势差 ≤ 1.7e-11（fp32 壳层舍入）、迭代数相同；3 分子基准冷编译 1 次（原 3 次）、热编译 0 次、热 0.456 s/帧；7 passed | `experiments/2026-12-02_jaxpbsa2_batch/README.md` |
| 3.10 profiling 与 CUDA | ✅（两项 CUDA 均不做） | CUDA 延拓门控关闭并采用交错拼接；S4 复合物完整单帧 64.98→52.66 ms、PDE 48.25→34.30 ms，迭代数不变；V-cycle 3.635→2.383 ms。粗层尾部改用纯 JAX 稠密矩阵，**2026-12-03 起为默认**（`PBParams`/`SolveConfig.mg_coarse="dense"`；**结果不再与此前逐位相同**，`"sweeps"` 复现旧结果）——三体系迭代数、真残差相同，ΔG 相对差 ≤ 8e-8；PDE S4 复合物 34.31→33.70 ms、配体 22.41→21.38、单离子 3.59→2.56；整帧 48.97→48.53 ms；**CUDA 粗层尾部用户决定不做**（收益上限约 S4 PDE 的 9%，未测） | `experiments/2026-12-03_jaxpbsa2_profile_after_prolong/README.md`、`experiments/2026-12-03_jaxpbsa2_dense_coarse/README.md` |
| Phase 4.1 固定离散场伴随 | ✅ | 新增 `solve_state_diff`：`custom_linear_solve` 包装线性 PCG，支持 b/ε/κ̄²/壳层值隐式梯度；前向与 `solve_state` 迭代数一致；12 个梯度/诊断测试通过，联合回归 41 passed | `tests/test_pb_differentiable.py`、设计稿 §3 |
| Phase 4.2 坐标导数（原子力） | ✅（含 2026-12-03 验收修复：拒绝 `gauss_selfcorr=True`） | 新增 `pb/forces.py`：gaussian + spl2/spl4，两态能量坐标梯度；支持 zero/dh_netcharge/mdh/sdh 边界。12 个力测试通过；联合回归 67 passed。binary/fraction/gaussian_gap 明确拒绝；平移诊断净力比约 1e-14 | `experiments/2026-12-03_jaxpbsa2_forces/README.md`、设计稿 §4 |
| Phase 4.3 可替换预条件器 | ✅ CPU 部分；GPU/峰值显存待测 | 19 个冻结问题 × Jacobi/MG/Chebyshev/DST 全部收敛（0/19 失败）。MG 迭代 7–15、相对 Jacobi 稳态几何平均 3.71×；Chebyshev 迭代更少但相对 MG 0.763×，DST 相对 MG 0.130×。保留新 API，不改默认；算子依赖插值 MG 不实施 | `experiments/2026-12-03_jaxpbsa2_preconditioners/README.md`、设计稿 §5 |
| 4.4 `srfm spl2` / `spl4` | ✅ | 主机端逐行复现 APBS `fillcoCoefSpline/4`，APBS 输入放开；8 例对拍面 ≤ 4.99e-7、场 ≤ 7.5e-7、残差 ≤ 1.24e-6；可微版本接入 `make_force_solver(srfm=)`，力与中心差分一致 | 对拍 README §12、RESULTS §28 |
| 4.4 `calcforce comps/total` | ✅ | `apbs/forces_ref.py`（APBS qf/db/ib 公式）、`make_force_solver(components=True, constants="apbs")`；APBS 16 例逐原子分量相对峰值 ≤ 2.4e-6，ion 绝对差 ≤ 9.2e-7 kT/Å；输入路径 mg-manual + chgm spl2/spl4 放开 | 对拍 README §13、RESULTS §29 |
| 4.4 `npbe` 与一般离子组成 | ✅ | `pb/nonlinear_ions.py`；能量按 APBS `Vpmg_energy`；APBS 8 例场 ≤ 4.2e-7、残差 ≤ 7.7e-7、有盐总能差 ≤ 3.5e-10 kT；Newton 近收敛停滞已修（全步残差减半即接受） | 对拍 README §14、RESULTS §30 |
| 4.4 派生场与可及度图 | ✅ | `apbs/derived.py`：lap/edens/ndens/qdens/smol/sspl/vdw/ivdw；APBS 5 例 0/1 图逐点相同、派生场 ≤ 9.1e-7 | 对拍 README §15、RESULTS §31 |
| 4.4 APOLAR（能量、力）与 `read parm flat` | ✅ | `apbs/apolar.py`、`formats/vparam.py`；APBS 6 例逐原子 SASA/WCA 与总非极性能在 12 位打印精度内；力 1 例逐原子 ≤ 1.2e-13 | 对拍 README §16、RESULTS §32 |

最近的测试记录（逐次见 ledger）：
- 2026-12-04 APOLAR 力：`test_apbs_apolar` 11 + APBS input/energy/compare 共 74 passed。
- 2026-12-04 4.4 APOLAR：`test_apbs_apolar`（9）与 APBS input/energy/derived/compare、formats 同批 83 passed。
- 2026-12-04 4.4 派生场：`test_apbs_derived`（6）+ `test_apbs_input` + `test_apbs_energy_outputs` 共 66 passed。
- 2026-12-04 4.4 npbe：`test_pb_nonlinear_ions`（9）+ `test_apbs_input` 共 55 passed（一次运行被中止 exit 137，重跑通过）。
- 2026-12-04 4.4 calcforce：force_components 7、apbs_input（新增 3）、pb_forces、apbs_compare、apbs_energy_outputs 同批 91 passed（改 1 个旧的“elecForce 未支持”测试为“未设 calcforce 仍列出”）。
- 2026-12-03 4.4 srfm spl2/spl4：surface_spline（APBS 9 + 可微 4）、forces 28、APBS input/compare/energy/surface_mol、focus、golden 同批共 113 passed（首轮 3 个 spl4 表面差分失败，δ 扫描确认是步长过小，改 δ=1e-4 后通过）。
- 2026-12-03 验收：forces/differentiable/preconditioners/multigrid/single_state/golden/batch 共 58 passed；修复后 `test_pb_forces` 13 passed，默认 `PBParams(surface="gaussian")` 调 `solve_forces` 报 ValueError。
- 2026-12-03 Phase 4.3：`test_pb_preconditioners`、`test_pb_multigrid`、`test_pb_single_state`、`test_pb_golden`、`test_pb_standalone`、`test_pb` 共 50 passed；收敛测试改为覆盖 Chebyshev 默认参数后，`test_pb_preconditioners` 6 passed。19 个冻结问题基准 76 行全部收敛。
- 2026-12-03 Phase 4.2：`test_pb_forces` 12 passed；联合 `test_pb_charges_bspline`、`test_pb_differentiable`、`test_pb_single_state`、`test_pb_golden`、`test_pb_standalone`、`test_pb` 共 67 passed。
- 2026-12-03 Phase 4.1：`test_pb_differentiable` 12 passed；联合 `test_pb_single_state`、`test_pb_golden`、`test_pb_standalone`、`test_pb` 共 41 passed。
- 2026-12-03 dense 设为默认后：`test_pb_multigrid`、`test_pb_single_state`、`test_pb_golden`、`test_pb_standalone`、`test_pb_batch`、`test_pb` 共 51 passed（golden 的 `u_sum` 容差 atol 1e-12 比中性偶极求和舍入噪声紧，改为 1e-8·‖u‖₂ 后通过）。
- 2026-12-03 稠密粗层尾部后：`test_pb_multigrid`（新增 3 个：fp64 稠密 vs 逐次 ≤ 1e-12、无合适层时逐位不变、`solve_state` dense vs sweeps）+ single_state + golden + standalone 共 24 passed；golden 9 例在 dense 下（`golden_dense.py`）MG 例迭代相同、g_pb 各位相同。
- 2026-12-03 延拓改写后：`tests/test_pb_multigrid.py`（对旧散射实现逐位，fp32/fp64、前导批维、m=1、矩形）12 passed；golden（含 MG 参考路径）+ standalone + single_state + PB 联合 41 passed。
- 2026-12-03 3.8/3.9 验收修复后：`test_pb_batch`、`test_apbs_energy_outputs`、`test_pb_observables_apbs`、`test_apbs_input`、`test_apbs_compare`、`test_pb_focus`、`test_apbs_constants` 共 72 passed。
- 2026-12-02 3.6/3.7 审查修复后：APBS 相关 9 个文件 80 passed。

单测在 181 CPU 上跑，没有跑全量 pytest；profiling 在 181 RTX 2080 Ti 上跑。

## 2. 新增代码一览

| 模块 | 职责 |
|---|---|
| `jaxpbsa/pb/single_state.py` | `PBProblem`、`PBSolution`、`SolveConfig`、`solve_state`（PCG / MG-PCG / DST / Newton，只解一态）；`solve_state_diff`（线性 PCG 隐式伴随） |
| `jaxpbsa/pb/forces.py` | gaussian + spl2/spl4 的两态能量坐标梯度；zero/dh_netcharge/mdh/sdh 边界；拒绝二值表面 |
| `jaxpbsa/pb/preconditioners.py`、`pb/dst.py` | 对称 Chebyshev V-cycle、常系数 DST-I 预条件器；`constant_coefficient_solve` 不改变原 `poisson_solve` |
| `jaxpbsa/pb/assemble.py` | 原 `make_frame_solver` 的静态准备与场组装；`MG_NODE_THRESHOLD` 移到这里 |
| `jaxpbsa/pb/observables.py` | 原子势、单态能（kT）、两态反应能（kcal/mol）、spl2 体积能量、spl4 B-spline 点能量、APBS `Vgrid_value` 采样与场能量分量 |
| `jaxpbsa/pb/standalone.py` | 独立数组入口、外部离散图入口 |
| `jaxpbsa/pb/batch.py` | 按网格形状/h/dtype/原子容量分组的批处理；padding 与物理零电荷原子显式区分；编译次数与帧时间 |
| `jaxpbsa/pb/nonlinear.py` | NPB Newton（从 `energy.py` 原样搬出） |
| `jaxpbsa/pb/boundary.py` | APBS `sdh`、`mdh` 边界，`apbs_lb()` |
| `jaxpbsa/pb/focus.py` | `mg-auto` 层网格、粗到细壳层插值、聚焦分区能量 |
| `jaxpbsa/pb/charges.py` | 现有 spl0 三线性分配；spl2/spl4 B-spline 分配、向量化分配/插值、节点处 custom JVP |
| `jaxpbsa/formats/pqr.py`、`dx.py` | PQR、ASCII OpenDX |
| `jaxpbsa/apbs/input.py`、`maps.py`、`run.py`、`__main__.py` | APBS 旧格式解析与支持范围检查、APBS 图导入、运行入口 |
| `jaxpbsa/apbs/constants.py` | APBS 3.4.1 常数：cgs 的 zmagic、zkappa2，源项比；`run_input(..., constants="apbs")` 用它逐值对拍（默认仍是 JAXPBSA 常数） |
| `jaxpbsa/apbs/surface_mol.py` | APBS `srfm mol`/`smol` 面介电、离子可及度（主机端 numpy fp64） |
| `scripts/apbs_compare.py` | 与 APBS 3.4.1 对拍：`--mode fixed/self/apbsmol/apbssmol`、`--salt`、`--bcfl`、`--auto CGLEN FGLEN`、`--chgm spl0/spl2/spl4` |
| `scripts/apbs_energy_compare.py`、`scripts/benchmark_batch.py` | 3.8 两 ELEC 能量/atompot 对拍；3.9 CPU fp64 冷/热编译基准（12-03 起只报告与逐个求解的差值，不再因非逐位相等而抛异常） |
| `scripts/profile_pb2.py` | 3.10 分阶段 profiling（首次 / 稳态中位数 / 累计峰值显存 / 最慢三阶段 HLO）；旧 `scripts/profile_stages.py` 未改 |
| `scripts/check_pb_force_translation.py` | Phase 4.2 孤立偶极合力/最大力随 h 的平移诊断 |
| `scripts/freeze_pb_problems.py`、`scripts/benchmark_preconditioners.py`、`scripts/summarize_preconditioners.py` | Phase 4.3 冻结问题集、四方法 CPU 基准与结果汇总 |

改动过的现有文件：`jaxpbsa/pb/energy.py`（改调单态核心，导入精简，重导出搬走的名字）、`jaxpbsa/pb/charges.py`（新增 `inside_mask`、spl2/spl4 分配、向量化分配/插值与节点 custom JVP）、`jaxpbsa/pb/observables.py`（新增 spl2 体积能量、spl4 B-spline 点能量、mobile 能量等）、`jaxpbsa/pb/__init__.py`（导出）、**`jaxpbsa/pb/multigrid.py`（2026-12-03：`_prolong_axis` 改为无散射交错拼接，API、算式不变，与旧实现逐位相同；同日新增 `build_dense_tail`、`v_cycle(..., dense=None)`、`make_preconditioner(..., coarse="sweeps", dense_max_n=1024)`，该函数自身默认仍 `"sweeps"`）**、`jaxpbsa/pb/single_state.py`（`SolveConfig.mg_coarse` 默认 `"dense"`、`mg_dense_max_n`；2026-12-03 新增 `solve_state_diff`，`solve_state` 未改）、`jaxpbsa/pb/energy.py`（**`PBParams.mg_coarse="dense"`、`mg_dense_max_n=1024`：2026-12-03 用户同意的默认变更，唯一一处改 `PBParams` 默认**）、`jaxpbsa/pb/assemble.py`（两处 MG 配置传入 `mg_coarse`）、`tests/test_pb_golden.py`（`u_sum` 容差依据）。离散格式、`operator.py` 未改。

## 3. 用户决定（原话 · 日期）

| 日期 | 原话 | 落实 |
|---|---|---|
| 2026-12-01 | "可以 然后你顺着这套往下干" | 登记设计稿，写总施工计划 |
| 2026-12-01 | "对的 不起子代理 你就慢慢做" | 会话内联执行，最终审查为作者自审 |
| 2026-12-02 | "先保持现状" | `KT_TO_KCAL`（对应 298.00 K，注释写 298.15 K）不改 |
| 2026-12-02 | "可" | 固定离散场对拍容差：剥离源项常数比后，场最大差/峰值 ≤ 1e-5，APBS 势相对残差 ≤ 1e-5；不用于自主构图 |
| 2026-12-02 | "继续开干" | 开 Phase 3 |
| 2026-12-02 | "慢慢来 做" | 3.2 细化计划含 Task D：APBS 输入的 `srfm mol` 改用 APBS 一致的图 |
| 2026-12-02 | "可 总之我继续往前进" | 3.4 细化计划写完直接执行 |
| 2026-12-02 | "是的 现有的 不动" | 3.5 新边界放新模块，`dh_boundary_values` 不动 |
| 2026-12-02 | "写  然后 后续施工计划也写了" | 本文件与后续施工计划 |
| 2026-12-02 | "你负责代码业务 。。。开工" | 执行 3.6；只读阶段不动 git/gh |
| 2026-12-02 | "继续往下干 我一起给你做审计" | 执行 3.7；保留现有 spl0 与默认参数 |
| 2026-12-02 | "全修" | 修 3.6/3.7 审查的全部发现（见 ledger "3.6/3.7 审查修复"），删除重复的文档 commit 草稿 |
| 2026-12-02 | "你把 3.8 3.9 做了" | 执行 3.8/3.9；3.8 与 APBS 对拍，3.9 批量与逐个求解逐位相等 |
| 2026-12-02 | "然后 你 负责 写 3。8 之后的设计" | 写 `docs/JAXPBSA_2_0_DESIGN_3_9_TO_4.md`；3.8 由另一窗口施工 |
| 2026-12-02 | "这个 没问题。。。 我试验过了" | GPU 可用（181 实测），撤销“JAX 只能走 CPU”的错误结论 |
| 2026-12-02 | "先挂起来  暂时不做" | 三轴不等间距挂起；APBS 输入里不等间距继续列为未支持 |
| 2026-12-03 | "验收功能" → "你先修好了 然后告诉我们接下来干嘛" | 验收 3.8/3.9；修 3.8 有盐 mobile 能量、3.9 公共原点平移 |
| 2026-12-03 | "你直接开干" | 开 3.10：profiling 完成，第一项 CUDA 算子原定为细层网格转移 |
| 2026-12-03 | 用户贴来两轮审查意见（5 条 + 3 条） | 写入设计稿 §2.5：两个原语而非一个 kernel；只实现/启用延拓；分开计时；数值与 FFI 契约；门控“纯 JAX 改写接近拷贝速度就停止 CUDA 延拓” |
| 2026-12-03 | "你这开干吧" | 采用无散射纯 JAX 延拓；CUDA 延拓门控关闭，重新 profiling 后重选阶段 |
| 2026-12-03 | "好了 你写state文档 我要 压缩上下文了" | STATE 更新 |
| 2026-12-03 | "好了我们继续" | 写设计稿 §2.7（第二项范围），先做纯 JAX 稠密粗层尾部门控 |
| 2026-12-03 | "可以 但是标一下" | `mg_coarse="dense"` 设为默认，并在代码注释、CHANGELOG、RESULTS、golden 测试、设计稿标注“结果不再与此前逐位相同”；CUDA 粗层尾部不做，设计稿 §2.7 (2) 标为不实施 |
| 2026-12-03 | "接着做它还是转 Phase 4，你定" → "开干" | 决定转 Phase 4，先完成 4.1 固定离散场伴随；ion dilation 保留为后续性能候选 |
| 2026-12-03 | "jixu" | 完成 Phase 4.2 坐标导数：gaussian + spl2/spl4 两态力、边界导数与平移诊断 |
| 2026-12-03 | "跑的怎么样 让我们继续" | 完成 Phase 4.3 CPU 基准与文档收口；MG 保持默认，Chebyshev/DST 保留新 API，算子依赖插值 MG 不实施 |
| 2026-12-03 | "你看我给代码大补了一波 ... 你验收 一下？" → "你先修问题" | 验收 3.10 稠密粗层、4.1–4.3：七个测试文件 58 passed；修力路径误加自项修正（拒绝 `gauss_selfcorr=True`） |
| 2026-12-03 | "你先修问题" → "好了我给提交了" | 19 份草稿已由用户提交；开 4.4 `srfm spl2/spl4`（写细化计划后直接执行） |
| 2026-12-03/04 | "你写好计划我就下班" → "好的我们继续" | 写 calcforce 细化计划；次日执行 C1、C2 |
| 2026-12-04 | "可以 继续往下做" → "好了我们继续" | 写 npbe 细化计划并执行 D1、D2 |
| 2026-12-04 | "可以   开干" | 写派生场细化计划并执行 |
| 2026-12-04 | "好的 然后 你继续 往下干" | 写 APOLAR 细化计划，执行 E1（SASA/SAV）、E2（parm flat + WCA） |
| 2026-12-04 | "可以 写吧你整个2.0还差什么" | 做 APOLAR 力（E3）；在 §7 列出 2.0 剩余项 |
| 2026-12-04 | "开始  fulda 给你玩收尾" | fulda 5090 跑 A.2：S4 GPU 前后对照、profiling、预条件器 GPU 基准（16.5 分钟） |
| 2026-12-04 | "暂时不做可以挂起来 然后你就可以 定了" | A.1 原生 CUDA 挂起；2.0 状态定为纯 JAX 实现 |

## 4. 未核实 / 未解释

- ~~zkappa2 比值、APBS 内部两个 Bjerrum 长度~~ **已核实（2026-12-02）**：APBS 源项与盐项用 cgs 常数（`vpbe.c:315-318`：N_A 6.022045e23、e_c 4.803242384e-10、k_B 1.380662e-16），边界用 SI 常数（`vunit.h`）。算出 zmagic 7042.98371、zkappa2(0.15 M) 1.2723949，复现日志；zkappa2 比 1.0005131 = 源项比 1.0004972 × N_A 比 1.0000159（之前的 1.000517 用了日志舍入值）；SI/cgs Bjerrum 长度比 0.99998797。
- **`VSMALL = 1e-9`**：取自 MALOC，快照里没有【未核实】；`VRINT = floor(x+0.5)` 已由参考球点数对 3.4.1 日志间接核实。
- **GPU 路径尚未跑过对照**：2026-12-02 实测（181）：`openmm_dev` 启动时仍打印 `jax_cuda12_plugin` 0.11.1 与 `jaxlib` 0.10.2 不兼容的警告，但 JAX 后端为 `gpu`、设备 `CudaDevice(id=0)`（2080 Ti），GPU 可用；用户 2026-12-02 原话："这个 没问题。。。 我试验过了"。此前“JAX 只能走 CPU”是 Claude 只看警告、未实测得出的错误结论，已更正。 Phase 1 的 S4 对照是 CPU fp32，GPU fp32 的前后对照还没有做。
- **未覆盖的输入**：零半径原子（三个对拍算例都没有）；APBS `gcent mol` 的中心定义只在 `run.py` 里按坐标范围中点实现，对拍脚本用的是显式坐标。
- **粗层耗时**：第一次 profiling 里“粗层启动延迟约 1.5 ms”来自单独 jit 调用，量到的是主机派发开销（与同尺寸拷贝参照同为约 0.13 ms），**不可靠**，已作废。重新 profiling 后改用“第 1 层以下 V-cycle 尾部作为单个 jit 函数”计时：0.626 ms，占 V-cycle 26.3%（`..._profile_after_prolong/vcycle_breakdown.json`、`hlo_attribution.json`）。
- **配体构图**：h 0.25 配体紧盒构图稳态约 27 ms、首次编译约 81 s；其中 ion dilation 13.23 ms，HLO 已融合，暂不列 CUDA 候选（`surface_breakdown.json`）。
- **GPU 时间测量的干扰**：2026-12-03 一次延拓计时被另一个进程占满 2080 Ti（PID 3352473，非本窗口进程），该次数据作废。
- **3.4.1 与 3.5 快照的差异**：对拍以 3.4.1 可执行文件为准，源码读的是 3.5 快照；目前所有对拍都对上，没有发现版本差异影响结果。

## 5. 环境与操作注意

- Python：`/home/ruigengji/miniforge3/envs/openmm_dev/bin/python`（生产环境，只运行）。单测前加 `JAX_PLATFORMS=cpu`。
- NFS 慢（2026-12-01 曾卡住）：**同一时间只开一个测试或对拍进程**；pytest 加 `-p no:cacheprovider`。
- zsh 不对未加引号的变量分词：多词参数不要放进一个变量（3.4 曾因此生成错误目录）。
- APBS 3.4.1：`/home/ruigengji/software/APBS-3.4.1.Linux/bin/apbs`（180/181/183 可见）。快照源码已摘出到 `experiments/2026-12-01_jaxpbsa2_apbs_src/`。
- 不跑 git；提交用 `.commit_drafts/`。
- **GPU 计时前先看 `nvidia-smi`**：181 的 2080 Ti 可能被别的进程占用；测量时要求无其他计算进程。单独 jit 调用的小数组计时会被约 0.13 ms 的主机派发开销淹没，粗层等小部件要在完整计算图内或用 nsys 测。
- CUDA 工具链：`openmm_dev` 内 `nvidia-cuda-nvcc-cu12` 12.9.86（与 `jax-cuda12-pjrt` 0.11.1 的 CUDA 12 运行时配套）；系统 `/opt/cuda` 为 13.5。FFI 头文件在 `jaxlib/include`。kernel 编译到项目目录，不改环境。
- `experiments/2026-12-01_jaxpbsa2_apbs_compare/` 现约 1.1 GB（主要是 DX），commit 草稿不提交 DX；是否删除由用户决定。`experiments/2026-12-01_jaxpbsa2_phase1/jaxpbsa_before/` 是重构前代码快照，不提交。

## 6. Commit 草稿（按顺序执行，均未执行）

1. `.commit_drafts/2026-12-02_0040_jaxpbsa2_phase1.md`
2. `.commit_drafts/2026-12-02_0040_jaxpbsa2_phase2.md`
3. `.commit_drafts/2026-12-02_phase3_mgdummy_srfm_mol.md`（3.1–3.3）
4. `.commit_drafts/2026-12-02_phase3_salt.md`（3.4）
5. `.commit_drafts/2026-12-02_phase3_bcfl.md`（3.5）
6. `.commit_drafts/2026-12-02_phase3_focus.md`（3.6）
7. `.commit_drafts/2026-12-02_phase3_bspline.md`（3.7）
8. `.commit_drafts/2026-12-02_phase3_review_fixes.md`（3.6/3.7 审查修复）
9. `.commit_drafts/2026-12-02_phase3_energy_outputs.md`（3.8）
10. `.commit_drafts/2026-12-02_phase3_batch.md`（3.9）
11. `.commit_drafts/2026-12-02_design_3_9_to_4.md`（3.9 起的设计稿）
12. `.commit_drafts/2026-12-03_phase3_accept_fixes.md`（3.8/3.9 验收修复）
13. `.commit_drafts/2026-12-03_phase3_prolong_jax.md`（无散射延拓）
14. `.commit_drafts/2026-12-03_phase3_profiling.md`（profiling 与重新 profiling）
15. `.commit_drafts/2026-12-03_phase3_dense_coarse.md`（稠密粗层尾部，默认变更）
16. `.commit_drafts/2026-12-03_phase4_1_adjoint.md`（固定离散场伴随）
17. `.commit_drafts/2026-12-03_phase4_2_forces.md`（坐标导数与原子力）
18. `.commit_drafts/2026-12-03_phase4_3_preconditioners.md`（可替换预条件器与冻结问题基准）
19. `.commit_drafts/2026-12-03_phase4_2_selfcorr_fix.md`（验收修复：力路径拒绝 gauss_selfcorr）

**用户 2026-12-03 已提交 1–19。** 新草稿：

20. `.commit_drafts/2026-12-03_phase4_4_srfm_spline.md`（`srfm spl2/spl4`）
21. `.commit_drafts/2026-12-04_phase4_4_calcforce.md`（`calcforce` 与力对拍）
22. `.commit_drafts/2026-12-04_phase4_4_npbe.md`（`npbe` 与一般离子组成）
23. `.commit_drafts/2026-12-04_phase4_4_derived_fields.md`（派生场与可及度图）
24. `.commit_drafts/2026-12-04_phase4_4_apolar.md`（APOLAR 能量、力与 read parm flat）
25. `.commit_drafts/2026-12-04_gpu_5090_evidence.md`（5090 GPU 证据）

多份草稿都列了 STATE、ledger、CHANGELOG、RESULTS：按顺序执行时，这些共享文档的当前内容会进第一份包含它们的 commit，后面的 commit 只带各自的新文件。

本文件、后续施工计划和 `CLAUDE.md` 的登记另由 `.commit_drafts/2026-12-02_phase3_docs.md` 补上。

## 7. 下一步与 2.0 剩余项（2026-12-04 盘点）

对照设计稿四阶段完成条件、附录 §1–§8、设计稿 3_9_TO_4 §6。

**已完成**：Phase 1–2；3.1–3.9；3.10（profiling、两项 CUDA 候选用纯 JAX 解决）；4.1–4.3（4.3 只有 CPU）；4.4 的 `srfm spl2/spl4`、`calcforce`、`npbe`、派生场与可及度图、APOLAR（能量与力）、`read parm flat`。

**剩余（按与设计稿完成条件的关系分组）**

A. 设计稿明写、尚未满足的完成条件
1. **原生 CUDA 算子**：设计稿阶段 3 完成条件要求“记录纯 JAX 与启用 CUDA 的端到端差异”。两项候选（延拓、粗层尾部）已用纯 JAX 改写解决或经用户决定不做，仓库内没有任何 CUDA kernel。5090 profiling（RESULTS §33）：S4 复合物整帧 10.29 ms，其中 MG-PCG 7.56 ms；配体紧盒整帧 18.01 ms，其中构图 4.52 ms。**2026-12-04 挂起**（用户 2026-12-04 原话："暂时不做可以挂起来 然后你就可以 定了"）：暂不做原生 CUDA；纯 JAX 为现行实现，阶段 3 的 CUDA 完成条件随之挂起。
2. ~~GPU 上的数值与性能证据~~ **2026-12-04 fulda 5090 完成大部分**（RESULTS §33）：Phase 1 GPU fp32 前后对照成立（差异 ≤ GPU 运行间差异 2.8e-4 kcal/mol）；4.3 预条件器 GPU 时间与峰值显存已测。**仍未做**：3.9 批处理（vmap）的 GPU 峰值显存与默认 chunk。
3. **阶段 4 “新算法有可复现收益”**：GPU 上同样没有新预条件器胜过 MG（Chebyshev 0.612×、DST 0.508×）——结论定为“没有新算法胜出，MG 保持默认”。

B. APBS 兼容范围内已列为未支持的组合（附录 §8 批次 2–3）
4. `mg-auto` 配：`chgm spl2`（分区体积能）、`calcenergy comps`、`calcforce`、`npbe`（分区 qm 与 extQmEnergy）、派生场写出。
5. `npbe` 配 `calcforce`（ib 力非线性分支）、`calcenergy comps`。
6. `calcforce` 配 `chgm spl0`（`qfForceSpline1`）。
7. 温度 ≠ 298.15 K（源项、κ、边界、能量单位需同时贯通）；三轴不等间距（用户 2026-12-02 挂起）。
8. `srfm spl3`；`bcfl mem` 与膜参数；`lrpbe/nrpbe`（快照 MG 拒绝）、`smpbe`（快照禁用）——后两类按附录只做识别与诊断。

C. 附录批次 4 与其余输入输出
9. `mg-para`（串行模拟分区、`pdime/ofrac`、分区能量与力汇总）。
10. YAML/JSON 输入（先确认快照哪些 schema 可执行）。
11. 输入格式：`READ mol pdb`（配参数文件）、`READ parm xml`、`usemap kappa`、DX `gz/dxbin`；输出格式 `uhbd/avs/flat`（目前只写 ASCII DX，atompot 为 flat）。
12. 其他求解家族（FE、BEM/TABI、Geoflow、PB-AM/SAM）：附录定为“只做外部运行器接口，有用例再议”。
13. 工具（附录 §7）：psize/inputgen、dxmath、mergedx 等，按需。

D. 已知的小缺口与风险
14. 零半径原子未覆盖；`gcent mol` 只按坐标范围中点实现（STATE §4）。
15. 现有 1:1 `npb_newton` 与新 Newton 同样的能量线搜索停滞风险（npbe 实测发现，现有函数按“现有的不动”未改）。
16. 提交：commit 草稿 20–24 未执行。

**下一步**：A.2 已在 fulda 完成（用户 2026-12-04 原话："开始  fulda 给你玩收尾"），A.3 定论为 MG 保持默认。A.1（原生 CUDA）2026-12-04 挂起。2.0 当前定为：纯 JAX 实现 + APBS 兼容范围见 §1/§7B–C 已列；剩余为 3.9 GPU 批处理显存（可选）与按用例的兼容项。

（以下为 4.4 之前的记录）


Phase 4.3 的 CPU 部分已完成：现有 MG 明显优于新候选，默认路径不变；Chebyshev/DST 保留为新 API，算子依赖插值 MG 不实施。GPU 时间与峰值显存尚未测量，如用户需要再单独安排。下一步可进入 Phase 4.4 中不依赖 GPU 的功能（派生场、`npbe`、`srfm spl2`），或先补 4.3 GPU 基准。APBS `calcforce comps` 对拍等待 4.4 的 `srfm spl2/spl4`。表面 ion dilation 保留为后续性能候选。4090/5090 正式计时前先给计划表，等用户说“跑”。
