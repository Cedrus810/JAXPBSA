# SDD ledger — plan: docs/superpowers/plans/2026-12-16-phase1-numerical-reliability.md

用户 2026-12-16 原话："开干"（对"背景 + 直接做"的回复）。执行方式：本窗口 inline（executing-plans）。

Setup: Ruling: 不建 git worktree、不 commit — 全局规则"git 命令先问"、项目惯例 commit 由用户执行；改主工作区，commit 写进 `.commit_drafts/2026-12-16_phase1_numerical_reliability.md` — 代价：没有逐任务的 git 区间，回滚靠本账本与草稿文件清单。
Setup: Ruling: 账本放 `experiments/2026-12-16_phase1/ledger.md` 而不是 `.superpowers/sdd/` — 项目规则"输出放项目目录 experiments/<日期>_<主题>/"；`.superpowers` 是否被 git 忽略未知 — 代价：换执行者时需指向此路径。
Setup: Ruling: 周期带电 Poisson 默认 background="uniform" — 用户 2026-12-16 "开干" 回复的是"背景 + 直接做"。

## Pre-flight（接口核对）
| 生产 → 消费 | 内容 | 结论 |
|---|---|---|
| T1 → T2/T3/T4/T5/T6 | outputs_finite、first_failure、STAGE_*、码 6–8 | 名称一致 |
| T1 → T9 | SolveDiagnostics（T9 文本里加到 result.py） | 归 T9 实现，T1 不做 |
| T2 → T3 | energy_and_forces 新键 failure_stage | 一致 |
| T7 → T9 | Lowered.t_scale；PeriodicLowered 需 t_scale | 一致 |
| T8 → T4/T9/T12 | Lowered.make_preconditioner；T4 先写内联 MG，T8 再改调 | 一致（T4 内联、T8 统一） |
| T9 → T10/T11/T12 | PeriodicLowered、projected_pcg、fft_preconditioner、apply_periodic | 一致 |
Task 1: complete (no commit — 草稿 #30；tests: pytest tests/test_v3_status_contract.py → 8 passed；回归 tests/test_v3_m03_m04.py tests/test_v3_m09.py → 23 passed)
Task 2: Ruling: hvp_report 只加 output_finite 与 grad_valid（= forward_valid ∧ 输出有限），不加 failure_stage — make_hvp 诊断只给布尔 forward_valid，没有两态状态码，硬给阶段会是编的 — 代价：HVP 失败时不能定位到溶剂态 / 参考态，需另调 energy_and_forces 查看
Task 2: complete (tests: pytest tests/test_v3_failure_stage.py → 4 passed；回归 tests/test_v3_m09.py tests/test_v3_consolidation.py → 18 passed，t2_regress.log)
Task 3: Ruling: 测试首次运行即通过（现有 vmap PCG 按样本掩码推进，坏样本不污染好样本），不改 energy_and_forces_batch — 计划 Step 2 预留了此情形；测试作为回归保留，容差按实测 × 10 收紧到 6e-14 — 代价：无
Task 3: complete (tests: pytest tests/test_v3_batch_isolation.py → 1 passed；好样本差 ≤ 5.5e-15)
Task 4: complete (tests: pytest tests/test_v3_observable_adjoint.py → 2 passed；对隐式 grad 2.0e-16，对差分 4.3e-7)
Task 5: Ruling: projected_cg 实际返回 (z, status, iterations, relres)，按实际顺序解包（计划写成 (z, it, rr, st) 并注明以源码为准）；另加中心差分独立对照 — 对 implicit grad 的差为 0，只证接线 — 代价：无
Task 5: complete (tests: pytest tests/test_v3_polarization_report.py → 3 passed；对差分 3.2e-10；失稳例 forward_status=UNSTABLE)
Task 6: complete (tests: pytest tests/test_v3_md_guard.py → 6 passed；pbcv.pb_compute_guarded 手动检查：inf 力被 hold 成上一有效力，n_invalid=1、n_held=1)
Task 6: Ruling: 测试多加一项 test_max_force_threshold_optional（验证默认不设阈值、给了才拦）— 计划接口里有 max_force 但没有测试 — 代价：无
Task 7: Ruling: with_params(temperature=) 保持只改 κ²（不另设 t_scale），默认温度改取 model.temperature_K — 线性 PB 中 l_B 与 kT 相消，二者数学等价，保持逐位不变 — 代价：with_params 的温度路径对 NPB 仍不可用（原本就报错）
Task 7: Ruling: focus.py（make_focus_energy、make_single_grid_energy）遇 temperature_K ≠ 298.15 报 ValueError — 其能量写法未贯通温度，静默算错不可接受 — 代价：focusing 暂不支持非 298.15 K
Task 7: Ruling: model_id 只在 T ≠ 298.15 时追加 ,T=… — 默认模型的 model_id 字符串不变，避免影响已有记录 — 代价：无
Task 7: Ruling: NPB 只做差分温度响应（与 LPB 斜率可区分），不做解析 dE/dT — 计划 Step 1 的测试即此；解析 NPB dE/dT 需放开 with_params 的 NPB 温度，留第三阶段参数反演 — 代价：NPB 无解析温度梯度
Task 7: complete (tests: pytest tests/test_v3_temperature.py → 4 passed；3.0 全套回归 140 passed / 1 skipped，pytest_v3_after_task7.log，56 min)
Task 8: complete (tests: pytest tests/test_v3_m07.py tests/test_v3_m08.py tests/test_v3_observable_adjoint.py → 16 passed；代码逐字搬家)
Task 9: Ruling: 周期介电图保留"半径 ≤ VPMGSMALL 的原子不进图"（计划代码写成 live 全 True）— 与 Dirichlet 版一致，否则零半径原子会留下半径 w 的假空腔 — 代价：无
Task 9: Ruling: 线性算符类命名 PeriodicOperator（计划写 _PeriodicOp），singular 不进算符（由 PeriodicLowered 判断）— 算符只需 apply/matvec，奇异性属于问题而非算符 — 代价：无
Task 9: Ruling: PeriodicLowered.linearize 对 NPB 先抛 NotImplementedError，任务 10 实现 — 计划把 NPB 放任务 10 — 代价：无
Task 9: complete (tests: pytest tests/test_v3_periodic_poisson.py → 5 passed；观测阶 2.02/2.01、晶格平移差 0、规范 7.8e-19；Dirichlet 回归 m03_m04/m05/m09 共 33 passed)
Task 10: Ruling: 增加充电积分测试（计划 Step 4 写为"另加"）并以 NPB 强场 q = 3 验证；NPB 内层 PCG 不投影（有盐非奇异）— 计划原文 — 代价：无
Task 10: complete (tests: pytest tests/test_v3_periodic_salt.py → 3 passed；弱场 3.8e-8、充电积分 1.7e-14)
Task 11: Ruling: Neumann 采用节点式有限体积——边界节点控制体积 ½（棱 ¼、角 ⅛）加权源项与 κ̄²，边界平面上的切向面面积减半加权面介电（新增 control_volume_weights、face_area_weights）— 计划只提到"控制体积"；第一版只加体积权重时制造解观测阶 1.0，补面积权重后 2.06/2.03 — 代价：Neumann 的 PBProblem 字段是加权后的（energy、residual 已一致）
Task 11: Ruling: Neumann FFT 预条件先除以控制体积权重再镜像延拓（A⁻¹r = R L_per⁻¹ E(W⁻¹r)）— 第一版未除权重，预条件不对称，带盐 Neumann 跑满 5000 次不收敛 — 代价：无
Task 11: complete (tests: pytest tests/test_v3_neumann.py tests/test_v3_periodic_poisson.py tests/test_v3_periodic_salt.py → 12 passed；观测阶 2.06/2.03)
Task 12: Ruling: 参考态边界规则集中到 PBModel.check_reference_boundary / default_reference_boundary（周期 / Neumann 参考态同边界；Dirichlet 族仍为 zero / coulomb），envelope（2 处）、hvp、implicit、Engine 改调 — 计划只说"扩为同边界"，集中一处避免四处各写 — 代价：无
Task 12: Ruling: PeriodicLowered.with_params 直接复用 Lowered.with_params（函数只用 model、ion_q、ion_s 与 dataclasses.replace）；PeriodicOperator 补 diagonal()（implicit 的 pcg_solve 接口需要）— 代价：两类 with_params 绑定在一起，改一处即两处生效
Task 12: Ruling: 周期无盐参考态没有另写 FFT 直接解分支——参考态 ε 处处 = ε_in，FFT 预条件即精确逆，PCG 一步收敛 — 计划写"直接走 FFT 一次求逆"，效果相同 — 代价：多一次算符作用
Task 12: complete (tests: pytest tests/test_v3_periodic_derivatives.py → 14 passed；力 vs 差分 1.8e-8、HVP 对称 ≤ 8.5e-13、HVP vs 力差分 8.2e-6、参数导数 ≤ 1.5e-6)；阶段收尾回归后台进行（run_final_regression.sh）
Task 12: Ruling: pb_model 增加 background、temperature_K 两个关键字参数（默认值不变）并加 tests/test_v3_engine_boundaries.py — 计划未列，但不加则第一阶段的周期 / 温度功能在公开接口上用不到 — 代价：公开接口多两个参数
Task 12: 注：tests/test_v3_engine_boundaries.py 的 RED 未单独观察——写测试时收尾回归正在跑（同一时间只开一个测试进程），实现先于测试运行；回归结束后运行该测试作为验证
Final review: 子代理（opus，全新上下文）只读审查，报告 1 Critical、4 Important、6 Minor（审查结论原文见本窗口 2026-12-16 记录）。
Final: Ruling: I1（相容阈值 1e-10）降为 Minor——fp64 实测相容偏差 6.5e-17，阈值不比噪声紧；真实 PQR 舍入的 1e-4 净电荷确实不中性，报 CONSTRAINT_FAILURE 正确；fp32 部分先受 M1 崩溃影响 — 代价若错：fp32 周期 / Neumann 修好 M1 后可能误报
Final: Ruling: I2（Neumann 及周期 background="none" 带电溶质时参考态必然 CONSTRAINT_FAILURE）不改代码——有失败标志，是边界约定问题，交用户定（给 Neumann 加背景，或构建期报 INVALID_MODEL）— 代价：Neumann 对带电分子目前不可用
Final: Ruling: 带电周期体系的 O(1/L) 有限尺寸项（审查"没法下结论"第 1 条）不处理——均匀背景约定的物理后果，是否加修正是设计决定，交用户 — 代价：周期带电能量含未修正的有限尺寸项
Final: minor (deferred): M1 周期 / Neumann fp32 下预条件把数组提升为 fp64，while_loop carry 类型不一致报 TypeError（periodic.py:142）
Final: minor (deferred): M2 parameter_gradients 的 out_ok 无条件排除 dE_dsalt / dE_dtemperature / dE_dion_conc（有盐 / NPB 时它们是有效输出）
Final: minor (deferred): M3 energy_grad_report 的 adjoint_valid 不查修正项有限性与前向状态；make_energy_force 的 grad_valid 不含输出有限性（pb_coupling 直接用它）
Final: minor (deferred): M4 pb_compute_guarded 的复用键只看 cvf 身份，换 context / name 时可能跨 context 沿用（该函数尚无调用方）
Final: minor (deferred): M5 model_id 不含 background
Final: fixed M6（测试缺陷，非库问题）：test_v3_engine_boundaries.py 参考半径改为 RAD × 10，与 test_v3_m09.py 同写法
Final: fixed C1（make_param_grad 把 T 写死 298.15）— test_param_grad_at_nondefault_temperature RED（能量差 2.6e-3 kcal/mol）→GREEN；envelope.py 改用 model.temperature_K
Final: fixed I4（周期无盐奇异时伴随右端未投影，伴随跑满迭代）— test_observable_adjoint_periodic_singular_converges RED（adjoint_status=1）→GREEN；Lowered.project_rhs 恒等、PeriodicLowered.project_rhs 去均值，用于 observable/energy 伴随右端与 _solve_jvp 转置 pcg 右端
Final: Ruling: I3（observable_grad 缺输入有限性检查）不改代码——test_observable_grad_flags_nonfinite_input 在修复前即通过；探针 probe_i3.py 实测坐标 NaN/inf、电荷 NaN、半径 NaN/inf 都使输出非有限、grad_valid=False；1e30 远坐标是有限输入，不属此类 — 代价若错：某种非有限输入产出有限垃圾而未被标记
Final: 修后定向回归 181 CPU：test_v3_temperature + test_v3_engine_boundaries + test_v3_observable_adjoint 11 passed（final_green.log）
Final regression（181 CPU，修复前代码，run_final_regression.sh）：3.0 全套 `-k test_v3` 166 passed, 1 skipped（2718 s，pytest_v3_final.log）；2.0 回归（M00 同一命令）258 passed（829 s，pytest_2_0_final.log），与基线 258 相同
Final: 修后受影响文件重跑（181 CPU）：periodic_poisson/periodic_salt/neumann/periodic_derivatives/m07/m08/consolidation/polarization_report 54 passed（1393 s，pytest_postfix.log）；加上 temperature/engine_boundaries/observable_adjoint 11 passed（final_green.log）
