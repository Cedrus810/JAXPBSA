# JAXPBSA 3.0 整体收口（2026-12-05，181 CPU）

用户原话（2026-12-05）："整体继续做一做"。计划：`docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-consolidation.md`。
数字以 `probe.json` 为准（`probe.py`；各段日志 `probe_*.log`）。

## 改动

| 项 | 代码 |
|---|---|
| C1 精度报告 | `Engine.precision()`：请求的 dtype、实际 dtype、x64 开关、是否被截断；同时进 `capabilities()["precision"]`。不拦运行 |
| C2 切线残差 | `make_hvp(..., diagnostics=True)`、`Engine.hvp_report`：两态切线方程相对残差 ‖K v̇ + F_f ḟ‖/‖F_f ḟ‖（jvp 直接算，不另求解）与前向有效标志 |
| C3 批量 | `Engine.energy_and_forces_batch`：vmap，逐样本状态；`capabilities()["batched"]` 随 forces 为真 |
| C4 公开封装 | `engine/particle.py`：`ParticleEngine`（pme / ewald_reference / open，nm、kJ/mol，含晶胞导数）、`PolarizationEngine`（QEq + 偶极，nm、kJ/mol）。重合位点的对相互作用在 `particle` 内部不计，所以 padding 坐标可以任意 |
| **bug 修复** | `pb/boundary.py:apbs_solute_center_radius`（2.0 文件）与 `functional/lower.py` 的 dh_netcharge 分支：原子与中心重合时 `norm` 的导数是 NaN，单离子 sdh 的坐标力全为 NaN。改为安全范数，取值逐位不变（`diag_nan_fp32.log` → `diag_nan_fp32_after.log`） |

## 结果

| 检查 | 结果 |
|---|---|
| x64 关闭时 `Engine(dtype=float64)` | 报告 actual = float32、truncated = True |
| Fast32（`dtype=float32`）vs Reference64：偶极 33³，tol 1e-4 / 1e-5 / 1e-6 | 能量相对 5.6e-7（三档相同）；力 / max\|F\| 1.6e-4 / 1.6e-5 / 9.6e-6；均 CONVERGED |
| 同上，S4 配体 97³ | 能量 2.6e-8 / 1.3e-7 / 5.2e-7；力 / max\|F\| 2.1e-4 / 2.2e-5 / 2.4e-5 |
| Fast32 计时（S4 配体，稳态，负载 4–10） | tol 1e-5 时 3.55 s；fp64 tol 1e-6 时 6.48 s（1.8×）。GPU 未测 |
| Fast32 的实际精度 | 场和求解是 fp32；W_out 的盒面求积是 fp64（权重为 numpy fp64），所以能量输出 dtype 是 float64，力是 float32（`diag_nan_fp32.log`） |
| HVP 切线残差（偶极，前向 tol 1e-10） | 切线 tol 1e-10 / 1e-6 / 1e-3 → 残差 9.5e-11 / 9.6e-7 / 9.3e-4；对应 HVP 误差（相对切线 tol 1e-12）— / 4.2e-5 / 3.3e-2（HVP 量级 77） |
| 失败注入 | max_iter = 3 → 两态 MAX_ITER、grad_valid = False；NaN 坐标 → NONFINITE、grad_valid = False、HVP forward_valid = False；极化求解 max_iter = 1 → MAX_ITER，NaN → NONFINITE |
| 批量（4 构象，第 3 个是 NaN） | 只有第 3 个是 NONFINITE / 无效；其余与单独计算差：能量 3.4e-13 kJ/mol、力 1.2e-11 kJ/mol/nm |
| 公开封装 vs 内部 × 单位因子 | PME 能量/力、极化能量/电荷/偶极/力：相对 ≤ 1.9e-15；PME 加 2 个重合 padding 槽位：能量差 4.5e-13，力有限 |
| 单离子 sdh 力（修复后）vs 中心差分 | δ = 1e-4 / 1e-5 / 1e-6 nm：1.3e-4 / 1.3e-6 / 1.4e-7（按 δ² 下降，之后到噪声底） |
| egg-box：单离子（q = 1，R = 0.2 nm，0.15 M sdh，spl4 w = 0.03 nm）在 8 个亚格点位置 | 能量极差 9.4 / 0.78 / 0.035 kJ/mol（h = 0.05 / 0.025 / 0.0125 nm；相对 2.4% / 0.20% / 0.009%）；最大力 274 / 46 / 5.2 kJ/mol/nm（连续极限下单离子在盒中心附近的力近似为 0，这里的力几乎全是网格伪力） |

测试：`tests/test_v3_consolidation.py` 与 `test_v3_m09.py` 同批 13 passed（`pytest_consolidation.log`）。`test_v3_m09` 里原来断言 `batched` 为假，按 C3 改为真。引用边界代码的 2.0 测试（`test_pb_boundary`、`test_pb_forces`、`test_pb_force_components`、`test_pb_differentiable`、`test_pb_single_state`、`test_pb_focus`、`test_pb_batch`、`test_apbs_input`、`test_pb_observables_apbs`）在安全范数修复后 121 passed（`pytest_2_0_boundary.log`）。3.0 全套 89 passed（`pytest_v3_all.log`，1553 s）。

## 追加（2026-12-05）：模型参数梯度

- 代码：`Lowered.with_params`（`functional/lower.py`）、`autodiff.make_param_grad`、`Engine.parameter_gradients`。包络定理对参数同样成立，所以每次只要 2 次求解。
- 对中心差分（每个 θ ± δ 重新建 Engine，PCG 1e-12；`probe_params.py` → `probe_params.json`）：ε_in、ε_out、盐离子强度在 lin sdh / mdh / dh_netcharge / zero、无盐 sdh、NPB sdh 上相对误差 ≤ 2.6e-8。NPB 只给 ε 的梯度。
- 测试：`test_model_parameter_gradients_match_fd`（`pytest_params.log`）。

## 追加（2026-12-05）：温度、表面窗口、离子排除半径、NPB 离子浓度（未完成清单第 7 项）

- `Lowered.with_params` 扩展到 temperature、swin、ion_radius、ion_conc_M。`Engine.parameter_gradients` 新增 `dE_dtemperature`（kJ/mol/K）、`dE_dswin_nm`、`dE_dion_radius_nm`（kJ/mol/nm）、`dE_dion_conc_molar`（NPB）。
- 3.0 的 `IonicNonlinear.energy` 改用不带 `float()` 的同公式写法，离子占比可以是可导量。占比为 Python 浮点数时，结果与 2.0 的 `ion_G` 相同。
- 温度：只对线性 PB。3.0 的无量纲写法里，u 与 J* 按 1/T 缩放、再乘 kT 换回 kcal/mol，两者抵消，所以 T 只经 κ²(I, ε_out, T) 进入能量。非线性 PB 的 Boltzmann 项处处含 T，给 NaN。
- 实测（`probe_params2.py` → `probe_params2.json`；每个 θ ± δ 重建 Engine）：
  - w 与离子半径：lin sdh / lin zero / NPB 1:1 / NPB 2:1 上相对误差 ≤ 2.8e-8；
  - NPB 离子浓度沿电中性方向（各浓度同比缩放）：≤ 7.5e-8；
  - 温度：只做了一致性检查 dE/dT = −(I/T)·dE/dI（相等到 1.7e-16）。模型里没有可以做差分的温度输入，所以这不是独立验证。
- 量级：dE/dw ≈ −986 kJ/mol/nm（偶极），即 w 改 0.01 nm，能量变约 10 kJ/mol。

## 过程记录

- 第一版在 `energy_and_forces` 的输出里加了字符串字段 `dtype`，导致它不能再被 `jax.jit` 包住，`scripts/benchmark_v3.py` 就是这么用的（`probe_pe.log` 第一次的报错）。已删掉，精度只通过 `precision()` 和 `capabilities()` 报告。
- egg-box 第一次跑时力全是 NaN，由此查出了上面的边界 bug。

## 结论与没做的

- Fast32 在 CPU 上已经达到能量 ~1e-7、力 ~2e-5（相对最大力）。Mixed（fp32 算符 + fp64 迭代修正）先不做，等 GPU 上实测 Fast32 的速度和误差再定。
- 默认网格 h = 0.05 nm（0.5 Å）比 spl4 平滑窗口 0.03 nm 粗，egg-box 效应明显：单离子能量随亚格点位置变化 2.4%，伪力约 270 kJ/mol/nm。用于 MD 或力相关的工作时，网格至少要 0.025 nm。
- GPU 基准仍待用户指定节点（全局规则 §4）。ErrorReport（总稿 §16.4，误差分项）没做。
