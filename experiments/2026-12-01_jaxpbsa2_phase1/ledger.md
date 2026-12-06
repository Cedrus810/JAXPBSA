# SDD ledger — plan: docs/superpowers/plans/2026-12-01-jaxpbsa-2-0.md

执行方式：用户 2026-12-01 原话"对的 不起子代理 你就慢慢做"——本会话内联执行，不起子代理。

- Ruling: 不建 worktree、不 commit、不用 skill 的 git 脚本 —— 全局 CLAUDE.md §1 禁止 git 命令；以本 ledger + `.commit_drafts/` 代替 —— 代价：无逐任务 commit 范围，审查按文件清单做。
- Ruling: 最终审查为作者自审（用户不要子代理）—— 弱于独立审查，交用户裁决。
- Ruling: 只跑与任务相关的测试，不跑全量 pytest —— 全局 CLAUDE.md §4 —— 代价：无关模块的回归不在本次覆盖内。

Pre-flight（接口一致性）：
- T2→T3：npb_newton 签名不变，T3 按关键字调用 —— 一致。
- T3→T4：PBProblem/SolveConfig/solve_state —— 一致；T4 reference_config 对 ref_solver="pcg" 显式 use_mg=False，与原代码一致。
- T4→T6：make_statics/solvent_config/assemble_solvent(boundary=) —— 一致。
- T6→T12/T13：problem_from_maps、inside_mask —— 一致。
- T9/T11→T12/T13：DXGrid、faces_from_apbs、rho_from_apbs、grid_from_dx —— 一致。

- Ruling: Task 8 提前到 Task 2 之前开工 —— 后台在线测试尚在 import 现有 jaxpbsa/pb，不能先改；Task 8 是独立新模块 —— 代价：无。
- Task 8: Ruling: 计划的 read_pqr 按固定前 6 列取记录名，读不了自身 write_pqr 的空白分隔输出（roundtrip 测试 RED）—— 改按首 token 判 —— 代价：无（APBS 本就是空白分隔）。
Task 8: complete (tests: JAX_PLATFORMS=cpu pytest tests/test_formats.py → 3 passed)
Task 9: complete (tests: JAX_PLATFORMS=cpu pytest tests/test_formats.py → 5 passed)
- Task 1: Ruling: S4 基线不在 183 GPU 上录，改为 181 CPU fp32、从代码快照 `jaxpbsa_before/` 跑（`run_s4_snapshot.py`）—— 183 进程 24 分钟卡在 NFS RPC（D 状态，CPU 9 s），且 181/183 共用的 openmm_dev 里 jax_cuda12_plugin 0.11.1 与 jaxlib 0.10.2 不兼容，JAX 两台都只能走 CPU；快照让基线与重构时序解耦 —— 代价：S4 对照是 CPU fp32，不是 GPU。已停掉 183 上自己起的 PID 2342396/2342395（kill 前 ps 核对）。
- Task 1: golden 录制（CPU fp64，9 算例全部 converged=1，耗时 9m23s，181 负载 38）；改代码前 test_pb_golden → 1 passed；在线测试重构前 31 passed（online_tests_before.txt）。
Task 2: complete (tests: pytest tests/test_pb_golden.py tests/test_pb.py -k 'golden or npb' → 5 passed, 16 deselected)
Task 3: complete (tests: pytest tests/test_pb_single_state.py → 5 passed)
- Task 5: Ruling: 制造解测试检验 Task 3 已有的 solve_state，没有新生产代码，无 RED 步 —— 计划本身如此 —— 代价：无。
Task 10: complete (tests: pytest tests/test_apbs_input.py → 9 passed)
Task 11: complete (tests: pytest tests/test_apbs_maps.py → 4 passed)
Task 5: complete (tests: pytest tests/test_pb_manufactured.py → 3 passed; max-err 8.32e-3/2.08e-3/5.18e-4, ratios 4.01/4.00)
Task 4: complete (tests: pytest test_pb_golden test_pb test_engineering_contracts test_pb_single_state → 68 passed; online 31 passed = 重构前 31 passed)
Task 6: complete (tests: pytest tests/test_pb_standalone.py tests/test_pb_golden.py → 4 passed)
Task 12: complete (tests: pytest tests/test_apbs_input.py → 10 passed)
Task 13: tests/test_apbs_compare.py → 2 passed（纯函数）
- Task 13: Ruling: apbs_compare.py 增加 scaled_by_source_ratio 指标（势、残差、能量按 4π·l_B,vac/zmagic 缩放后再比）—— ion 算例全部差值都等于该常数比 5.0e-4，不剥离就看不到离散误差 —— 代价：多一组字段，原始指标不变。
Task 13: complete（固定场三算例跑完，README §2；tests/test_apbs_compare.py → 2 passed）
Task 14: complete（自主构图三算例跑完，README §3；待用户裁决容差/常数/srfm mol）
Task 7: complete (S4 前后逐位相同；phase1 测试 74 passed；README、CHANGELOG 已写)
Task 15: complete (phase2 测试 24 passed；CHANGELOG、RESULTS §24 已写)
- Task 13: 发现（非偏离）：KT_TO_KCAL=0.5921868 对应 298.00 K（注释 298.15 K），造成与 APBS 5.0e-4 比例差；主工程冻结未改，交用户。
Final review: self-review (no subagent tool —— 用户要求不起子代理)
- Final: minor (deferred): apbs/run.py 的 `gcent mol` 取分子坐标范围中点，未与 APBS 实测核对（对拍脚本用显式 xyz 中心，没走这条路径）。
- Final: minor (deferred): run.py 写出的 dielx/y/z DX 为 nx-1 层（APBS 写 nx 层），已在 DX 注释里写明，未做 APBS 侧读回测试。
- 用户 2026-12-02 原话："先保持现状" —— KT_TO_KCAL（298.00 K）不改；已写入 RESULTS §24、对拍 README §1/§4、CHANGELOG。
- 用户 2026-12-02 "可"：固定离散场对拍容差 1e-5（场最大差/峰值、APBS 势相对残差，剥离常数比后）；已写入 RESULTS §24、对拍 README §4、计划 Global Constraints。

## Phase 3
- 3.1: Ruling: 不单独写细化计划，直接做 —— 只构图不求解、3 个测试、无数值/模型取舍；用户 2026-12-02 "继续开干" —— 代价：少一份审阅文档。3.2 起有设计取舍的任务仍先写细化计划。
3.1: complete (tests: pytest tests/test_apbs_input.py → 13 passed；mg-dummy 图与求解所用图逐元素相同，solve_state 未被调用)
- 3.2: 细化计划已写 docs/superpowers/plans/2026-12-02-jaxpbsa-2-0-srfm-mol.md，待用户审阅。
- 3.2: 用户 2026-12-02 原话："慢慢来 做" —— 按细化计划执行，含 Task D（对拍通过后 APBS 输入 srfm mol 改用 APBS 一致的图）。
3.2 Task A: complete (tests: pytest tests/test_apbs_surface_mol.py → 4 passed；参考球点数 1936/1740 与 3.4.1 io.mc 一致，VRINT=floor(x+0.5) 由此间接核实)
3.2 Task B: complete (tests: pytest tests/test_apbs_surface_mol.py → 7 passed)
3.2 Task C: complete（ion/dipole/s4lig 逐面 0 不同：823875/823875/2738019 面；缩放后场 maxrel 4.0e-7/3.8e-7/6.1e-7，残差 8.9e-7/5.4e-7/1.26e-6，均 ≤ 1e-5）
3.2 Task D: complete（run.py srfm mol → mol_faces_apbs；write diel* 写 APBS 全 n 层；tests: test_apbs_input/surface_mol/maps/compare/formats → 32 passed）
3.2: complete。上次自审的 deferred minor "dielx/y/z 少一层" 已随 Task D 解决。
3.3: complete (smol_smooth 与 C 参考循环逐位相等；APBS 对拍面介电 maxrel 3.2e-7、场 ≤ 5.9e-7、残差 ≤ 1.25e-6；tests: test_apbs_surface_mol + test_apbs_input → 24 passed)
- 3.4: Ruling: apbs_compare.py 有盐时未把离子半径传给 mol_faces_apbs（参考球点数随 max(srad, irad) 变）→ s4lig 有盐 235 面不同；修正脚本（run.py 本就正确）—— 代价：无。
- 3.4: Ruling: surface_mol 的球内判定改为 APBS 网格坐标系算式 (pos − h·i)²、求和顺序 (dz²+dy²)+dx²；SAS 回滚改为 KD 树取候选 + 同一算式判定 —— ion 有盐时 2 个可及度节点恰在球面上（d²−16 = 7e-15）判反；新增取等测试 RED→GREEN —— 代价：无。
3.4: complete（三算例面介电/可及度逐点 0 不同；APBS 常数重解场 maxrel ≤ 7.4e-7、残差 ≤ 9.4e-7；无盐 mol/smol 6 算例在新算式下复跑不变；APBS 测试 39 passed）
- 3.4: 误操作记录：zsh 下未加引号的 $spec 未分词，生成 3 个名含 '--salt' 的无盐目录；已删除（删前 ls 核对），正确重跑。
- 3.5: Ruling: sdh/mdh 新函数放新模块 jaxpbsa/pb/boundary.py（上级计划写 operator.py）—— 用户 2026-12-02 "现有的 不动"，新模块让 operator.py 零改动 —— 代价：无。
- 3.5: Ruling: 新测试 test_run_input_shell_equals_boundary_function 原 rtol 1e-12 比 DX 写出精度（11 位有效数字）还紧，改 1e-9；第一批参数化测试 ("bcfl sdh" 应列为未支持) 改为 bcfl focus —— sdh 已支持 —— 代价：无。
3.5: complete（12 算例壳层差 ≤ 3.5e-6、场 ≤ 7.6e-7、残差 ≤ 3.5e-6；tests: test_pb_boundary 5 + test_apbs_input 23 → 28 passed；operator.py 零改动）
- 2026-12-02 用户 "写  然后 后续施工计划也写了"：已写 docs/JAXPBSA_2_0_STATE.md、docs/superpowers/plans/2026-12-02-jaxpbsa-2-0-phase3-rest.md，登记进 CLAUDE.md 与总计划。
- 3.6: 能量口径已从 vpmg.c Vpmg_qfEnergyPoint/extEnergy 核实：盒内原子替换为当前层势，盒外保留上层能量，线性取 ½；补入后续计划。
- 3.6: Ruling: APBS 3.4.1 拒绝第一层 bcfl focus（"Can't focus first calculation!"），mg-auto 第一层保留 zero/sdh/mdh，后续层自动 focus；解析器明确列出该限制。
- 3.6: Ruling: 首版 focusing 能量递推误将盒内旧能量重复计入，s4lig 暴露（差 6578.8 kT）；改为 E_new = E_old + Σ_inside(q u_new − q u_old)，复跑差 −0.01445 kT。
- 3.6: complete（tests: test_pb_focus + test_apbs_input + test_apbs_compare → 34 passed；ion/dipole/s4lig mg-auto 场 ≤ 7.5e-7，能量差 ≤ 0.0145 kT）。
- 3.7: 源码口径已核实：spl2 每轴 3 点、spl4 每轴 5 点；越界节点丢弃；spl2 与 usemap charge 走体积能量，spl4 走点能量。PQR 路径无永久多极项。
- 3.7: Ruling: 首版节点循环少访问 ceil+reach 端点，非格点位置丢电荷（单测电荷守恒失败）；改为 floor−reach … ceil+reach 后，C 参考逐位相等、电荷守恒通过。
- 3.7: Ruling: mg-auto + spl2 的分区体积能量尚未实现，输入检查明确拒绝，不静默改用点能量。
- 3.7: 环境记录：NFS 曾导致 JAX 导入与 APBS 读 PQR 长时间 RPC 等待；停止自启进程、待恢复后串行重跑，未改环境。
- 3.7: complete（tests: test_pb_charges_bspline 8 + test_apbs_input 31 + test_apbs_compare 3 → 42 passed；六个 APBS 对拍电荷图 ≤ 4.9e-7、场 ≤ 7.4e-7、能量 ≤ 0.0051 kT）。

## 3.6/3.7 审查修复（用户 2026-12-02 原话："全修"）
- 修 1：run.py mg-auto 收敛 = 各层都收敛（原只看最细层）；test_mg_auto_reports_unconverged_coarse_level RED→GREEN。
- 修 2：focus.py 平移逻辑抽成 _reposition，照 nosh.c 下端平移后重查上端、"Both ends" 可达；test_reposition_rechecks_upper_end_after_lower_shift RED→GREEN。test_focus_levels_shift_up_from_lower_end 为覆盖测试，修前即通过（该路径原本正确）。
- 修 3：focus_energy_kT 改用照 Vpmg_qfEnergyPoint 的取值 _point_potential_apbs（盒面上原子取边界节点值）；test_focus_energy_atom_on_upper_face_uses_boundary_value_like_apbs RED→GREEN。
- 修 4：input.py mg-auto 的 cglen/fglen 三轴间距不等时列入未支持；test_mg_auto_unequal_spacing_is_listed_not_raised RED→GREEN。
- 修 1–4 后：pytest tests/test_pb_focus.py tests/test_apbs_input.py → 41 passed。
- 核实：APBS cgs 常数 vpbe.c:315-318（N_A 6.022045e23, e_c 4.803242384e-10, k_B 1.380662e-16）→ zmagic 7042.98371、zkappa2(0.15) 1.2723949，复现日志；zkappa2 比 1.0005131 = 源项比 1.0004972 × N_A 比 1.0000159；SI/cgs Bjerrum 比 0.99998797。STATE §4 两条未核实项由此解释。
- 修 5：新增 jaxpbsa/apbs/constants.py 与 run_input(constants="apbs")（默认 "jaxpbsa" 行为不变）；test_apbs_constants.py 2 + test_apbs_input 2 RED→GREEN。对拍脚本 mg-auto：JAX 输出写 jax/ 子目录、补 APBS 势残差、用 APBS 常数直接比较。
- 修 6：补 mg-auto 对拍（第一层 sdh；0.15 M + sdh）。8 算例场 ≤ 8.6e-7、残差 ≤ 2.2e-6、能量差 ≤ 9.0e-4 kT。s4lig 能量差 −0.0145 → 7.6e-4 kT：旧值来自日志 zmagic 舍入（5.3e-7 × 28845 kT）。
- 文档：删除我写的重复草稿 .commit_drafts/2026-12-02_jaxpbsa2_state_and_plan.md（与 _phase3_docs.md 重复，删前 ls 核对）；STATE §1/§2/§3/§4/§6、README §9.1、CHANGELOG、RESULTS、后续计划已更新。
- 审查修复完成：tests 9 个文件 → 80 passed。
- 2026-12-02 用户 "然后 你 负责 写 3。8 之后的设计"：已写 docs/JAXPBSA_2_0_DESIGN_3_9_TO_4.md，登记进 CLAUDE.md、STATE 必读与后续计划；3.8 由另一窗口施工。
- 更正（2026-12-02）：用户原话"这个 没问题。。。 我试验过了"。181 实测 openmm_dev 的 JAX backend=gpu、CudaDevice(id=0)、2080 Ti 矩阵乘正确；jax_cuda12_plugin 不兼容警告照常打印但不影响 GPU。Task 1 Ruling 中"JAX 两台都只能走 CPU"是 Claude 只看警告、未实测的错误结论；S4 基线改在 CPU 的真正原因只剩 183 的 NFS 卡顿。已更正 STATE §4、设计稿 §2.1、后续计划 3.10、Phase 1 README、CHANGELOG。
- 用户 2026-12-02 原话："先挂起来  暂时不做" —— 三轴不等间距挂起；已写入设计稿 §6/§8、后续计划 4.4、STATE §3。APBS 输入的不等间距仍列为未支持，代码不变。

## 3.8 / 3.9（用户 2026-12-02 原话："你把 3.8 3.9 做了"）
- 3.8: 源码口径核实：`Vgrid_value` 用 floor/ceil 八项三线性插值，距任一边界 <1e-4 Å 时吸附相应索引；`Vpmg_qfAtomEnergy` 不吸附。LPBE 的 APBS 日志 fixed energy = 0.5*qfEnergy，mobile=0，dielectric 为面场能量积分。
- 3.8: Ruling: APBS 日志 kJ/mol 换算必须用 `vunit.h` 的 SI 常数（2.4789716973924802 kJ/mol/kT），不能用源项 cgs 常数；首版误用 cgs 导致换算大 1000 倍，单离子对拍失败后修正。
- 3.8: Ruling: APBS fixed/dielectric 日志只打印 `%g`（6 位有效数字），s4lig 分量差 0.01016 kT 是输出舍入；总能量与逐原子日志为 12 位有效数字，差 ≤ 7.17e-9 kT。
- 3.8: complete（tests: test_pb_observables_apbs + test_apbs_energy_outputs + test_apbs_input + test_apbs_compare → 53 passed；ion/dipole/s4lig 溶剂化能差 ≤ 8.8e-9 kT，atompot 文件逐值一致）。
- 3.8: ion 网格加密 h=1.0/0.5/0.25 → −126.013906/−129.764663/−124.975656 kT，三次收敛但非单调；按计划只记录，不设门槛，不宣称趋近 Born −138.4。
- 3.9: Ruling: 细化设计原先把坐标平移到公共原点共享编译；CPU fp64 实测非格点平移会改变最后几位，不满足逐位相等。实现改为逻辑组仍按形状/h/dtype/容量分组，但原点静态子组分别编译；代价是不同原点增加编译次数。
- 3.9: Ruling: padding 原子必须同时放到盒外且半径/电荷置 0；只置半径 0 时若恰落在格点仍可能参与 rasterize。物理零电荷原子保留半径，照常参与介电。
- 3.9: complete（tests: test_pb_batch → 7 passed；3 分子 49³ CPU fp64 基准冷编译 3 次、热编译 0 次、热中位数 0.417 s/帧；势/原子势/迭代/能量与逐个求解逐位相等）。
- 文档：STATE、CHANGELOG、RESULTS §24、对拍 README §11、批处理 README、后续计划与设计稿已同步；提交只写 `.commit_drafts/`，未运行 git/gh。

## 3.8/3.9 验收与修复（用户 2026-12-03 原话："验收功能"、"你先修好了 然后告诉我们接下来干嘛"）
- 验收发现 1（3.8）：run.py 把 mobile 能量写死为 0；APBS LPBE 有盐时 mobile = ½Σ zkappa2·κ·u²·h³/zmagic。修：observables.mobile_energy_kT + run.py 传 κ̄²；test_mobile_energy_matches_apbs_linear_formula、test_components_mobile_energy_with_salt RED→GREEN；APBS 3.4.1 核对 ion/dipole mobile 在日志 6 位精度内。
- 验收发现 2（3.9）：按原点拆子组使不同分子从不合批（3 分子冷编译 3 次）；设计判据是 rtol 不是逐位。实测平移势差 1.2e-16（zero）/1.7e-11（dh_netcharge，壳层 fp32）、迭代数相同。修：同组平移到公共原点一次编译；测试判据 1e-7×峰值（fp32 壳层舍入）；删除 benchmark_batch.py 的逐位异常门（挡住正常工作）。3 分子冷编译 1 次，热 0.456 s/帧。
- 更正我设计稿 §1.4 的错误依据（“原点之差是 h 的整数倍”）。
- 测试：test_pb_batch 7 passed；test_pb_observables_apbs + test_apbs_energy_outputs 17 passed。
- 3.10: Ruling: profiling 新写 scripts/profile_pb2.py，不改 scripts/profile_stages.py —— 设计稿 §2.2 写“只加，不改现有输出”；新脚本按 2.0 单态核心分阶段并写 JSON/HLO —— 代价：两个 profiling 脚本并存。

## 3.10（用户 2026-12-03 原话："你直接开干"）
- profiling 完成：181 2080 Ti fp32，S4 复合物 / 配体 / 单离子 × MG/Jacobi；运行 11m48s（编译为主，比预告的“几分钟”长）。溶剂态 PDE 占 47–93%。
- V-cycle 拆分（S4 复合物）：3.63 ms，细层限制+延拓 1.32 ms（最大），粗层约 1.5 ms（启动延迟），细层平滑接近带宽。
- 选择（设计稿 §2.3 规则）：第一项 CUDA 算子 = 细层网格转移（限制+延拓）；第二项 = 粗层尾部合并。
- 工具链：/opt/cuda nvcc 13.5；openmm_dev 内 nvidia-cuda-nvcc-cu12 12.9.86（与 jax-cuda12-pjrt 0.11.1 的 CUDA 12 运行时配套）。计划用 12.9 编译到项目目录，不改环境。
- 3.10 审查（用户 2026-12-03 贴来的 5 条意见）逐条核对成立。决定写入设计稿 §2.5：两个原语而非一个 kernel；分开计时显示细层限制 0.20 ms ≈ 拷贝，延拓 1.52 ms 是目标；先试纯 JAX 无散射延拓（与现有逐位相同），速度计时被他人 GPU 进程（PID 3352473，非本窗口，未动）干扰作废待重测；数值契约（布局、fp32/fp64、--fmad=false、2γ_n·T|x| 判定、掩码在外）；原语不注册导数（4.1 不需要）；开关 make_preconditioner(transfer=) / SolveConfig.mg_transfer，默认不变；batch 用 broadcast_all。
- 更正：profiling README 中“粗层启动延迟约 1.5 ms”改为未核实（单独调用测到的是派发开销）；“限制+延拓 1.32 ms”注明是往返。设计稿 §2.4“转置=自身”注明只对 apply_operator 成立。
- 3.10 审查第 2 轮（用户 2026-12-03 贴来 3 条）：§2.4 原语对拍改为引用 §2.5 判定公式；第一项只实现并启用 prolong_cuda（限制走 JAX），开关 prolong="jax"|"cuda_fine"|"cuda_all"，先 fine-only 端到端；补 FFI 契约：只接受 C 连续（wrapper 声明行主序布局）、用当前 CUDA stream 不同步。
- 3.10 门控：GPU 空闲重测纯 JAX 无散射延拓 —— 细层 fp32 1.34→0.30 ms（拷贝 0.24 ms）、fp64 2.13→0.38 ms（拷贝 0.33 ms），逐位相同。结论：停止 CUDA 延拓，按 §2.3 在采用改写后重新 profiling 再选。
- 3.10 采用改写（用户 2026-12-03 原话："你这开干吧"）：`multigrid._prolong_axis` 改为交错拼接，API、算式、边界与默认路径不变；新增 `tests/test_pb_multigrid.py`，覆盖 fp32/fp64、前导批维、m=1 与矩形形状，对旧 scatter 参考 12 passed。联合回归 `test_pb_multigrid + test_pb_golden + test_pb_standalone + test_pb_single_state + test_pb` → 41 passed（含 golden 的 MG 参考路径）。设计稿 §2.5 与 profiling README 已把 CUDA 延拓标为停止，FFI 契约保留为候选。
- 3.10 重新 profiling（采用改写后，MG 三体系）：S4 复合物完整单帧 64.98→52.66 ms、PDE 48.25→34.30 ms、迭代 9→9；配体 82.21→60.49 ms、PDE 30.90→22.35 ms、迭代 8→8；单离子 5.19→4.46 ms、PDE 4.39→3.63 ms、迭代 6→6。V-cycle 3.635→2.383 ms，PDE fusion 320→222。第 1 层以下粗层尾部单 jit 0.626 ms（26.3% V-cycle），粗层 `_smooth` 128 fusion、最粗层 98；下一项 CUDA 算子改为粗层尾部合并。配体构图拆分 ion dilation 13.23 ms 最大，但 dilate HLO 已融合，暂不作第一项。证据：`experiments/2026-12-03_jaxpbsa2_profile_after_prolong/`。
- 误操作：第一次重跑 profiling 时误设 `JAX_PLATFORMS=gpu`，JAX 报 backend `rocm` 不存在；改为 `JAX_PLATFORMS=cuda` 后实测 backend=gpu、CudaDevice(id=0)，重跑成功。未改环境。
- 2026-12-03 用户 "好了 你写state文档 我要 压缩上下文了"：STATE 全面更新（日期、必读加 §2.5 与三份 README、测试记录、multigrid 改动、用户决定排序与两轮审查、粗层计时作废说明、GPU 计时注意、工具链、草稿 1–14 顺序、下一步=粗层尾部先写范围再对拍）；CLAUDE.md 状态句同步。
- 2026-12-03 用户 "好了我们继续"：3.10 第二项先写范围（设计稿 §2.7），按 §2.5 (1b) 先例先做纯 JAX 门控——稠密粗层尾部（第 k≥1 层零初值 ⇒ 尾部是线性映射，每次求解预算 n_k×n_k 矩阵，`precision=HIGHEST`）。`multigrid.build_dense_tail`、`v_cycle(dense=)`、`make_preconditioner(coarse=, dense_max_n=1024)`、`SolveConfig.mg_coarse/mg_dense_max_n`，默认 `"sweeps"` 逐位不变。181 2080 Ti fp32：原语 fp32 稠密误差与逐次同量级（vs fp64 3.3e-8 / 2.7e-8），fp64 两者差 ≤ 4.5e-16；端到端三体系迭代/真残差相同，ΔG 相对差 ≤ 8e-8，PDE 34.31→33.70 / 22.41→21.38 / 3.59→2.56 ms；构造 0.8–2.0 ms/求解。第 1 层起尾部 0.711→0.420 ms（拷贝下限 0.114）。CPU：新增 3 测试，联合 24 passed；golden dense 下 MG 例迭代相同、g_pb 各位相同。是否设默认、是否做 CUDA 尾部交用户。证据 `experiments/2026-12-03_jaxpbsa2_dense_coarse/`。
- 2026-12-03 用户 "可以 但是标一下"：`PBParams.mg_coarse`、`SolveConfig.mg_coarse` 默认改为 `"dense"`（assemble 的 solvent/gap-reference 配置传入；`make_preconditioner` 自身默认仍 sweeps，nonlinear/gauss_selfcorr 不受影响）。标注写入 energy.py 注释、CHANGELOG、RESULTS §24、test_pb_golden 文首、设计稿 §2.7、实验 README §6：结果不再与此前逐位相同，`"sweeps"` 复现旧结果。CUDA 粗层尾部不做（§2.7 (2) 标为不实施）。golden 改默认后失败于 `dipole_mg_refpcg.u_sum`（−2.18e-11 vs −1.46e-11，=1.2e-15·‖u‖₂，舍入）——atol 1e-12 比求和噪声紧，改为 1e-8·‖u‖₂；上一轮“golden 各项一致”漏看 u_sum，已在 README 更正。PB 测试 6 文件 51 passed。生产入口 S4 复合物交替 30 次：dense 48.53 / sweeps 48.97 ms；第一次 7 次先后执行的计时中位数与最小值矛盾，作废。

## Phase 4.1（用户 2026-12-03 原话："接着做它还是转 Phase 4，你定" → "开干"）
- 决定：转 Phase 4，先做固定离散场伴随；ion dilation 保留为后续性能候选。
- 核实：JAX 0.10.2 `custom_linear_solve` 的 solve/transpose_solve 签名为 `(matvec, b)`，`has_aux=True` 可返回诊断；matvec 闭包中的 ε/κ̄² 与右端 b/u_bc 会进入隐式梯度。
- 实现：`single_state.solve_state_diff` 新增，`solve_state` 未改；完整网格对称系统 `M A M v + (I−M)v = M(b−Ag)`，前向 tol 按 `‖b‖/‖rhs‖` 缩放以匹配原迭代数，伴随用常规 tol；预条件器内部黑盒、不求导；从 `jaxpbsa.pb` 导出。
- 测试：`test_pb_differentiable.py` 12 passed，覆盖前向/Jacobi/MG sweeps/MG dense、零 RHS、暖启动、q 两原子、20 随机 ε 面、20 随机 κ̄² 节点、20 随机壳层点、MG dense 梯度。联合 single_state/golden/standalone/PB 共 41 passed。
- 容差：δ ∈ {1e-2,1e-3,1e-4,1e-5} 扫描；q/ε/κ̄²/壳层分别取 1e-4/1e-3/1e-2/1e-2，绝对误差峰值约 2e-7/1.1e-6/6.4e-6/1.5e-8，取峰值 ×10。
- 文档：设计稿 §3 已移除“JAX 闭包求导未核实”并记录实施/验证；STATE、CHANGELOG、RESULTS §25、CLAUDE.md、后续计划与 commit 草稿同步。未运行 git/gh。

## Phase 4.2（用户 2026-12-03 原话："jixu"）
- 范围核实：spl2 体积能可用；spl4 需 B-spline 插值能量保持 C³。`gaussian_density` 可微但 3σ 紧凑截断处不连续；`gaussian_gap` 的 GCS 表面由二值 `rasterize_spheres` 构成，坐标梯度恒 0，不能作为光滑力模型。决定只支持 gaussian + spl2/spl4，binary/fraction/gaussian_gap 明确拒绝。
- 实现：新增 `pb/forces.py` 的 `make_force_solver`/`solve_forces`，组合构图、`solve_state_diff` 与两态能量；支持 zero/dh_netcharge/mdh/sdh 边界和 zero/coulomb 参考边界；从 `jaxpbsa.pb` 导出。新增向量化 B-spline 分配/插值，spl4 反传编译从超时降到约 2.5 s（17³ 代表算例）。
- 误操作与修复：首轮平移诊断在 h=0.5 发现 spl2 节点处自动微分选中 `jnp.where`/`abs` 的错误单侧分支，配分函数梯度不为零、x 方向力与有限差分相差约 880 kcal/mol/Å。为 spl2/spl4 权重注册与 APBS `dbspline2/dbspline4` 一致的 `custom_jvp`；前值不变，节点梯度修复。新增节点回归测试。
- 测试：`test_pb_forces.py` 12 passed，覆盖 ion/dipole × spl2/spl4、dh_netcharge/mdh/sdh 边界、S4 配体 4 个坐标分量、拒绝路径；B-spline 测试 14 passed。联合 forces/charges/differentiable/single_state/golden/standalone/PB 共 67 passed。
- 平移诊断：孤立偶极 gaussian+spl2、零边界，h=1.0/0.5/0.25 Å 的 `|ΣF|/max|F_i|` = 3.85e-15/9.32e-15/1.51e-14，三网格均收敛；只记录，不设门槛。证据 `experiments/2026-12-03_jaxpbsa2_forces/`。
- 文档：设计稿 §4、STATE、CHANGELOG、RESULTS §26、CLAUDE.md、后续计划与 commit 草稿同步。未运行 git/gh。

## Phase 4.3（用户 2026-12-03 原话："跑的怎么样 让我们继续"）
- 冻结问题集：19 个 NPZ（ion/dipole/S4 配体 × 3 介电比 × 2 盐，加 S4 复合物一例），fp32 六数组 + fp64 参考解，共 439,326,892 bytes；MG-PCG dense tol=1e-12 全部收敛，relres ≤ 8.7e-13。
- 实现：新增 `pb/preconditioners.py`（λmax 幂迭代、对称 Chebyshev correction/V-cycle、常系数 DST-I 预条件器）；`pb/dst.py` 新增 `constant_coefficient_solve`，原 `poisson_solve` 不变；从 `jaxpbsa.pb` 导出。现有 Jacobi/MG 默认路径未改。
- 误操作/失败：首轮默认 `degree=2, alpha=4.0` 在两个真实离子算例上 5000 迭代不收敛；定向诊断显示谱区间过宽，改为 `degree=4, alpha=2.5` 后 19 例全部收敛。旧结果作废。
- 基准：181 CPU fp32、tol=1e-6、reps=3。Jacobi/MG/Chebyshev/DST 均 0/19 失败；迭代 127–301 / 7–15 / 5–9 / 21–56；相对 Jacobi 稳态几何平均 1.00× / 3.71× / 2.83× / 0.483×；相对 MG 0.269× / 1.00× / 0.763× / 0.130×。最大 L2 误差 2.29e-6 / 9.48e-7 / 1.84e-6 / 2.34e-6。
- 决定：MG 保持默认；Chebyshev/DST 保留新 API 与对照；不继续实施算子依赖插值 MG。唯一 S4 复合物上 Chebyshev 快 6.7%，但 n=1 且误差更大，不足以改默认。
- 限制：CPU-only；JAX CPU `memory_stats` 无 `peak_bytes_in_use`，`peak_bytes=null`。最大算例 MG/Chebyshev setup 65.86/20.77 s、首次求解 100.65/103.75 s，属冷编译。GPU 时间/峰值显存未测。
- 测试：preconditioners/multigrid/single_state/golden/standalone/PB 共 50 passed；把收敛测试改为覆盖 Chebyshev 默认参数后，preconditioners 6 passed。
- 文档：设计稿 §5.4、STATE、CHANGELOG、RESULTS §27、CLAUDE.md、后续计划、实验 README 与 commit 草稿同步。新增 `scripts/summarize_preconditioners.py` 校验并汇总 report。未运行 git/gh。

## 验收 3.10 稠密粗层与 Phase 4.1–4.3（用户 2026-12-03 原话："你看我给代码大补了一波 你看看 接下来干嘛  你验收 一下？" → "你先修问题"）
- 复跑：test_pb_forces/differentiable/preconditioners/multigrid/single_state/golden/batch → 58 passed（181 CPU，6m33s）。
- 发现：`PBParams.gauss_selfcorr` 默认 True，`surface="gaussian"` 时 forces.py 把按 spl0 标定的自项修正加进 spl2/spl4 能量；修正对坐标只连续（gauss_selfcorr.py `min(f,1-f)` 折叠）。测试一律 `gauss_selfcorr=False`，未覆盖。实测单离子 h=0.5 spl2：能量 −328.50（关）/ −1133.12（开）kcal/mol；跨 x=0.25 ±1e-4 Å 力 −1.03/−0.71（关，跳差随间距线性缩小，连续）/ +103.2/−104.9（开，断开）。
- 修：make_force_solver 遇 gauss_selfcorr=True 报 ValueError；删去力能量中的 self_correction 与无用导入；新增 test_gauss_selfcorr_is_rejected。test_pb_forces 13 passed；默认 PBParams(surface="gaussian") 调 solve_forces 报 ValueError。

## 4.4 srfm spl2/spl4（用户 2026-12-03 原话："好了我给提交了"，回应"提交后开始做 4.4 srfm spl2/spl4"）
- 读源码：pbeparm.c:237-248（spline 必须给 swin）、755-765；vpmg.c fillcoCoefSpline 4758-4986、fillcoCoefSpline4 7259-7750；vacc.c Vacc_splineAccAtom 460-504；VPMGSMALL=1e-12（vhal.h:459）。细化计划 docs/superpowers/plans/2026-12-03-jaxpbsa-2-0-srfm-spline.md。
- Task A：apbs/surface_spline.py（主机 numpy fp64，逐原子连乘 + VPMGSMALL 跳过，spl4 epsz/kappa 用 dist2、epsx/epsy 用 VSQR(dist)）；input.py 放开 spl2/spl4、缺 swin 报错、spl3 仍未支持；run.py 两处构图统一为 _faces_and_access；apbs_compare.py 新增 --mode apbsspl2/apbsspl4（有盐重解改用本方可及度，mol 模式数值不变）。
- 测试判据更正（我自己设紧了）：spl4 系数 smoothstep 测试原写 1e-10，实测 p(e)−1=3.8e-10（单项式基抵消），改为 64ε·Σ|项|；run_input 写出 DX 用 %.10e，原 array_equal 改为 rtol 1e-10。
- 对拍 8 例全部在容差内（面 ≤ 4.99e-7、场 ≤ 7.5e-7、残差 ≤ 1.24e-6、能量差 ≤ 7.6e-3 kT），见对拍 README §12。
- Task B：pb/surface_spline.py（log 空间连乘，内核计数精确 0，不做 VPMGSMALL 跳过）；forces.make_force_solver(srfm=, swin=)，srfm 给定时不看 params.surface/gauss_selfcorr。
- 首轮 3 个 spl4 表面差分失败（差 ~5e-5）；δ 扫描：spl4 δ=1e-3..1e-7 差 −1.9e-5/−3.9e-7/+2.7e-5/−3.6e-4/+6.1e-3，是多项式求值噪声 /δ，梯度正确；spl2 正常。spl4 表面差分步长改 1e-4，判据不变。表面+力 28 passed；同批回归共 113 passed。
- 2026-12-03 用户 "你写好计划我就下班"：读 vpmg.c Vpmg_qfForce/qfForceSpline2/4、Vpmg_dbForce、Vpmg_ibForce，vacc.c Vacc_splineAccGradAtomNorm，routines.c 力输出（comps 逐原子只在日志 %4.3e；flat 只写 calcforce total 净力 %1.12E），APBS 3.4.1 --help 有 --output-format=flat。写 docs/superpowers/plans/2026-12-03-jaxpbsa-2-0-calcforce.md（C1 JAX 分量分解 + APBS 公式参照，C2 APBS 对拍），未开工。

## 4.4 calcforce（用户 2026-12-04 原话："好的我们继续"）
- 核实计划 §5：printElecForce（routines.c:3675）逐原子 12 位输出 → C2 用 PRINT elecForce；Norm4 χ≤0 零梯度、χ>1 截 1 而 mygrad 不截。srad 默认 1.4（pbeparm.c:147，摘出到 experiments/2026-12-01_jaxpbsa2_apbs_src/）。
- C1：apbs/forces_ref.py（qf/db/ib + grad_norm，原子内向量化；VASSERT 情形改抛 ValueError）。首版 _dbspline2 是我凭印象写的，未照源码，改用 charges.py 已核对的导数实现。forces.make_force_solver(components, constants, return_fields)：四份坐标分别进电荷图/面介电/κ̄²/壳层。
- C1 实测：表面 spl2 qf/db/ib 2.3e-12/1.0e-13/1.1e-11；表面 spl4 db 8.1e-8、ib 4.4e-6 → 原占位判据 1e-6 失败。量化：R+irad=3.8 Å 时 ε·Σ|c_k|e^k=3.0e-7，fp64 值/导数对 40 位精确值最大差 1.5e-7（R=1.8 Å 时 2.3e-9）。判据取实测 ×10：spl2 1e-10，spl4 5e-5。7 passed。
- C2：apbs_compare.py --force SRFM CHGM [--salt]；16 例全部 rc=0、JAX 收敛。dipole/s4lig 分量相对峰值 ≤ 2.4e-6；ion 绝对 ≤ 9.2e-7 kT/Å（力在零附近）。s4lig 在 bcfl zero 下净力 ~60 kT/Å，两边一致（接地盒像电荷）。
- 输入路径：input.py 放开 calcforce（mg-manual + chgm spl2/spl4；usemap charge、mg-auto 仍列出）、PRINT elecForce/force（未设 calcforce、各块不一致仍列出）；run.py _force_outputs 用 forces_ref 公式。run_input vs JAX 分量实测 qf 5.5e-12、db 3.3e-13（相对峰值），判据 ×10 → 1e-10·峰值（原写 1e-8 是暂定）。
- 旧测试 test_print_force_is_recognized_but_unsupported 按计划改为 test_print_force_requires_calcforce。同批 91 passed。

## 4.4 npbe（用户 2026-12-04 原话："可以 继续往下做" → 会话中断后 "好了我们继续"）
- 读源码：pmgc/mypdec.c eval_boltzmann_vec（ccf=zkappa2·κ、s_j=c_j/(2I)、exp 截断 ±85）、vpmg.c Vpmg_ctor2 zks2、Vpmg_energy（有盐 qf−diel−qm，零盐 ½qf）、Vpmg_qmEnergyNONLIN、vcap.h EXPMAX=85。pmgc 与 vcap 摘出到 experiments/2026-12-01_jaxpbsa2_apbs_src/。计划 docs/superpowers/plans/2026-12-04-jaxpbsa-2-0-npbe.md。
- D1：pb/nonlinear_ions.py。1:1 与现有 npb_newton 差 2.6e-19。2:1 测试首版用全网格峰值作参照（峰值在电荷中心、无离子项），我的测试写错，改为离子区。9 passed。
- D2：input.py 放开 mg-manual npbe（mg-auto、calcforce、calcenergy comps 列出）；run.py _solve_npbe；apbs_compare.py --npbe。8 例对拍全部在容差内。
- 问题与修复：ion×3 1:1 Newton 60 步未收敛（停在 1.66e-10·‖b‖）。诊断：最大残差 2.8e-5 在离子区边上，非舍入；能量 Armijo 近收敛被大自能的舍入支配。改为全步残差减半即接受：4 步到 3.2e-13；该例对拍重跑：场 6.3e-8、残差 5.0e-7、总能差 2.7e-10 kT。其余 7 例为修复前结果（未重跑）。现有 npb_newton 同样设计，未改（按"现有的不动"）。
- 一次测试运行被中止（exit 137，原因未查），重跑 55 passed。

## 4.4 派生场（用户 2026-12-04 原话："可以   开干"）
- 读源码：vpmg.c Vpmg_fillArray 917-1170、vgrid.c Vgrid_curvature/gradient（摘出 vgrid.c）、vacc.c vdwAcc/ivdwAcc/molAcc/fastMolAcc、routines.c:2815-2935 写出参数。源码与附录不一致处：lap = 二阶导平均（/3），edens = ε|∇u|²（附录写 −∇·ε∇φ），以源码为准并在附录注明。
- apbs/derived.py；input.py 放开 8 种写出（mg-dummy 不能写需电势的 4 种、sspl 需 swin、mg-auto 未放开）；run.py _derived_field；apbs_compare.py --derived。
- 单测 1 例我算错几何（(0,1.5,0) 探针可达），改 (0,1.0,0)。6 passed。
- 对拍 5 例：0/1 图逐点相同；sspl ≤ 5.0e-8；派生场 ≤ 9.1e-7；固定电势检验 ≤ 7.3e-7。同批测试 66 passed。

## 4.4 APOLAR（用户 2026-12-04 原话："好的 然后 你继续 往下干"）
- 读源码：apolparm.c（全部参数必填、srfm 只 sacc、dime/glen 弃用）、nosh.c NOsh_parseAPOLAR（必须 name）、routines.c initAPOL/energyAPOL/printApolEnergy、vacc.c Vacc_SASA/atomSurf/totalSAV/wcaEnergyAtom、vclist.c 自动区域（中心包围盒 ± 1.42(r_max+sradPad)）、valist.c readPQR（有 parm 时 q/R/ε 全部覆盖）、vparam.c flat 解析与查找（不分大小写、只查第一个同名残基组）。摘出 apolparm/vclist/vparam/valist 与 vparam-amber-parm94.dat。计划 docs/superpowers/plans/2026-12-04-jaxpbsa-2-0-apolar.md。
- E1：input.py ApolarBlock、PRINT apolEnergy 按 APOLAR 块解析；apbs/apolar.py；run.py。首版 _print_outputs 的 labels 循环先用 elecs 索引 apol 编号（会越界），改为 apolEnergy 分支先处理。对拍 ion/dipole/s4lig（s4lig 两网格）：逐原子 SASA ≤ 8e-12、总能差 ≤ 3.5e-11（12 位打印精度），SAV 与 %g 一致。
- E2：formats/vparam.py、read parm flat 放开、run.py 覆盖 + WAT OW；ALA 片段（parm94 原子名，人工几何）两网格：逐原子 WCA ≤ 6.5e-13、总能差 ≤ 5.8e-12。
- 测试 test_apbs_apolar 9；同批 83 passed。E3（APOLAR 力）未做。
- APOLAR 力 E3（用户 2026-12-04 原话："可以 写吧你整个2.0还差什么"）：读 forceAPOL、Vacc_atomdSASA（mode 0 只重算自身面）、Vacc_atomdSAV（解析式）、Vacc_wcaForceAtom、printApolForce。APBS 口径怪处照搬并标注：存的是未乘 γ/p 的原始量；comps 打印 tot = −(γ·sasa + p·sav + bconc·wca)；PRINT apolForce tot = 三项直接相加。我的单测首版要求双原子 dSASA 镜像对称到 5%，实测 −9.53/+10.68（参考球不关于 x 对称），改为只检查符号。对拍 ALA 片段逐原子相对峰值 ≤ 1.2e-13。回归 74 passed。STATE §7 写入 2.0 剩余项盘点。

## 收尾 A.2 GPU 证据（用户 2026-12-04 原话："开始  fulda 给你玩收尾"）
- fulda 实测直接 NFS 挂载 /home/ruigengji（代码最新、输出立即可见），更正记忆里的“6h 同步”。5090 开跑前空闲。
- run_all.sh 顺序：T1 S4 前后对照 ×5、T2 profile_pb2、T3 预条件器 19×4 + S4 复合物逐方法峰值；17:28–17:45，全部 rc=0。
- 误操作：ssh 启动命令挂住，pids.txt 记到的是 ssh 包装 shell（3810225），真实作业 3810226（setsid）；已补记，停掉本地 ssh 后作业不受影响。Monitor 在作业刚结束时报“NOT RUNNING”，实际 ALL DONE 已写入（竞态），非失败。
- 结果见 experiments/2026-12-04_jaxpbsa2_gpu_5090/README.md、RESULTS §33。
- 2026-12-04 用户 "暂时不做可以挂起来 然后你就可以 定了"：A.1 原生 CUDA 挂起；STATE §7、设计稿 §2、CLAUDE.md 标注；commit 草稿 25 补入设计稿。
