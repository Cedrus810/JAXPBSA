# JAXPBSA 3.0 细化设计：落到现有代码上

2026-12-04 · Claude 起草，待用户审阅 · 上位设计稿：`JAXPBSA_3.0_DESIGN.md`（仓库根，用户 2026-12-04 Draft 0.1，下称"总稿"）

用户原话（2026-12-04）："本来就是 3.0 是2.0 之后的东西啊"；"但是 对面快做完了你把这个 3.0 细化细化"。

本稿不改总稿，只把总稿各节落到 2.0 结束时的代码上：哪些已有、离散约定具体是什么、每个 P0 里程碑做什么、怎么验收、哪些事要用户定。代码行号以 2026-12-04 工作区为准。

## 必读

1. `JAXPBSA_3.0_DESIGN.md`（总稿）
2. `docs/JAXPBSA_2_0_STATE.md`（2.0 现状、用户决定、环境注意）
3. `docs/JAXPBSA_2_0_DESIGN_3_9_TO_4.md` §3–§5（伴随、力、预条件器的实施记录）
4. 本文件

## 0. 前提

- **3.0 从 2.0 收尾后开始。** M00 冻结的基线就是 2.0 的最终状态（最后一份 2.0 commit 草稿被用户提交之后）。
- **2.0 的"现有的不动"沿用**（用户 2026-12-02 "是的 现有的 不动"）：`make_frame_solver`、`TripletSolver`、`PBParams` 默认值、`solve_state`、`solve_state_diff`、`pb/forces.py` 的公开行为都不改。3.0 新能力放在新模块里，旧入口作为总稿 §18 的兼容层保留，数值由 `tests/test_pb_golden.py` 锁定。
- **总稿 §2.1/§6.4 的失败处理落成"状态与有效标志"，不是默认抛异常。** 求解未收敛时返回状态码和 `grad_valid=False`；strict 模式由调用者显式打开。现有容错（PCG 重启、Newton 回溯、MG 回退）不改成报错。
- **容差一律按实测定。** 总稿 §16.2 的 1e-10 / 1e-5 / 1e-6 / 1e-4 是首轮建议值。实际门槛沿用 2.0 §3.3 的做法：δ 扫描找截断误差与舍入误差的平衡点，取实测峰值 × 10，写进测试注释。

## 1. 2.0 底座与 3.0 里程碑对照

| 3.0 | 已有（文件:行） | 缺口 | 工作量判断 |
|---|---|---|---|
| M01 数据结构 | `GridSpec`（`pb/grid.py:16`，origin/shape/h，标量 h）；`PBProblem`/`PBSolution`（`pb/single_state.py:24,33`）；`ACCUM_DTYPE` 与 x64 策略（`jaxpbsa/__init__.py:24-30`）；批处理的 padding/零电荷区分（`pb/batch.py`） | `System`（positions/charges/radii/atom_mask）PyTree；单位元数据；带状态码的结果类型 | 小：包一层，不动底层 |
| M02 离散算符与粒子↔网格伴随 | 7 点守恒通量 `apply_operator`（`pb/operator.py:18`）；spl2/spl4 分配与插值互为转置（`charges.py:123,201`，节点 custom_jvp）；制造解收敛比 4.01/4.00（`tests/test_pb_manufactured.py`） | 显式的离散内积 M；随机向量转置测试；IR 能量 ↔ `apply_operator` 一致性测试 | 小 |
| M03 Functional IR | 无。但非线性 Newton 内部已有凸泛函 `energy(u)`（`pb/nonlinear_ions.py:105-109`），APBS 能量 `qf − diel − qm`（`nonlinear_ions.py:151`）就是它的驻值 | IR 本体、lowering、能力声明 | **中：3.0 的主要新代码** |
| M04 求解器 | PCG（真残差判据、重启、停滞退出，`pb/solver.py:16`）；MG-PCG（dense 粗层）；Chebyshev、DST（`pb/preconditioners.py`） | 状态码；P0 **不需要** GMRES/MINRES（见 §5.4） | 小 |
| M05 光滑介电与反应场 | `gaussian`（`surface.py:229`）、`srfm spl2/spl4` 可微版（`pb/surface_spline.py`，C¹/C³） | Born/介电球解析测试；平滑偏差的分离；总稿 §5.1 的 quintic smoothstep 需用户定（§8 D3） | 小到中 |
| M06 线性隐式微分、能量与力 | `solve_state_diff`（`single_state.py:112`，custom_linear_solve，对 b/ε/κ̄²/壳层可导）；两态坐标力（`pb/forces.py:69`），对拍 APBS calcforce 16 例 | 包络定理力路径（§4.2）；梯度有效标志 | 小 |
| M07 非线性 PB | 一般离子 Newton（`nonlinear_ions.py:73`），APBS 对拍 8 例；1:1 sinh（`pb/nonlinear.py:39`） | 隐式微分（无 custom_root）；NPB 力；充电积分测试 | 中 |
| M08 HVP / 约化 Hessian | 无 | 全部 | **中到大** |
| M09 发布 API | `pb/__init__.py` 导出、`apbs/run.py` 入口 | `Engine`、`capabilities()`、文档、基准 | 中 |
| M10–M16 | 无（Coulomb 壳层求和 `operator.py:94` 可作直接求和参考） | 全部 | 见 §7 |

结论：P0 里真正要新写的是 **M03、M07 的隐式部分、M08**。其余是给已有代码补契约、状态码和测试。

## 2. 离散约定（落实总稿 §3、§3.5、§4.3）

### 2.1 变量与度量

- 原始变量 u = eφ/(k_BT)，单位 kT/e，放在节点 `[nx,ny,nz]` 上。壳层 g 是 Dirichlet 值，内点 v 是未知量，u = g + v（与 `solve_state_diff` 的分法相同）。
- 现有离散方程：(A u)_i = Σ_faces ε_f (u_i − u_j)/h² + κ̄²_i f(u_i)，右端 b = 4π l_B,vac ρ（`charges.py:218`）。
- 物理能量（kT）与节点求和之间的度量：

  M = h³ / (4π l_B,vac) · I

  验证：线性零边界时，J* = (h³/4πl_B)·½ bᵀu = ½ h³ ρᵀu，正好等于现有 `state_energy_volume_kT`（`observables.py:102`）。
- **均匀网格下 M 是常数倍单位阵，所以 A 的物理伴随就是 Aᵀ = A。** 总稿 §4.3 对非欧氏度量的区分只在非均匀网格（P2）上才起作用。P0 照总稿把 `inner` 写进算符契约，但实现是常数倍点积。

### 2.2 驻值泛函

在 2.1 的度量下，离散泛函为（g 视为显式参数，只对 v 驻值）：

J(v; x) = (h³/4πl_B) · [ bᵀu − ½ Σ_faces ε_f (Δu)²/h² − Σ_i κ̄²_i G(u_i) ]，u = g(x) + v

- 线性 PB：G(u) = ½u²。非线性一般离子：G(u) = Σ_j s_j (e^{−q_j u} − 1)（`nonlinear_ions.py:68`）。
- −J 就是 Newton 现在用的凸泛函 `energy(u)`（`nonlinear_ions.py:105`）。两者差常数因子和符号，常数因子是度量。
- J 对 v 的梯度 = −(h³/4πl_B)·(内点残差)，所以"能量是唯一参考定义，残差由它求导得到"（总稿 §4.1）在 P0 模型上直接成立。M02 的测试就是检查 `jax.grad(J)` 与 `apply_operator − b` 在内点上舍入级一致。

### 2.3 能量定义：零边界与非零边界

| 情况 | ½ ρᵀu h³（现有、APBS 线性口径） | J*（变分驻值） |
|---|---|---|
| g ≡ 0，线性 | 相等 | 相等 |
| g ≡ 0，非线性 | 不是自由能（总稿 §3.3） | APBS `npbe` 能量 = J*（`nonlinear_ions.py:151` 已实现） |
| g ≠ 0（`sdh`/`mdh`/`dh_netcharge`/参考态 `coulomb`） | 差一个边界功项 | 驻值，可用包络定理 |

**2026-12-05 修订（M05 实测推翻下面的原定）：** 非零 Dirichlet 边界下 J* 比物理能量多出盒外场能 W_out；参考态（ε_in）里这一项很大：Born 离子 ε_in=1、盒半长 6 Å 时 ΔJ* 比 ½ρᵀΔu 低 22.8 kcal/mol（Born 能的 28%），力差 5–21%。3.0 的物理能量改为 **U = ΔJ* − ΔW_out**，W_out = −(1/8πl_B)∮ g ε_out ∂_n g dS 只依赖 x，包络定理仍成立；U 与 ½ρᵀΔu 只差 O(h) 离散差（h=0.25 时 0.15%，h=0.125 时 0.075%）。见 `experiments/2026-12-05_jaxpbsa3_m05/README.md`。

~~**定（Claude，可推翻）：** 3.0 的主能量用 J*；½ρᵀu 作为兼容观测量保留，2.0 和论文的数值都走它。~~（原文保留）两者在 2.0 冻结问题集（`experiments/2026-12-03_jaxpbsa2_frozen_problems/`，19 例）上的差值在 M00 用 CPU 算一次，写进基线。这样"边界功有多大"是实测数，不是推断。

### 2.4 两态反应场

ΔU = J*_solv − J*_ref。两态共用同一网格、同一电荷映射 S、同一度量，满足总稿 §3.4"可比较"的要求。网格自能在两态中按同一离散抵消。`gauss_selfcorr` 按 spl0 标定，对坐标只连续，**不进 3.0 能量**（同 2.0 §4.2 验收修复的理由）。

## 3. 光滑性：哪些模型能声明哪一阶导数

这张表决定 `capabilities()` 的取值（总稿 §5.1、§5.3、§13.1）。

| 组件 | 选项 | 对坐标的光滑性 | 能声明 |
|---|---|---|---|
| 电荷映射 | spl0 三线性 | C⁰（格面上导数跳） | energy |
| | spl2（`_bspline2_weight`，二次 B 样条） | C¹ | energy、force |
| | spl4（`_bspline4_weight`，四次 B 样条） | C³ | energy、force、hvp |
| 介电面 | binary / fraction / `gaussian_gap`（含二值 GCS） | 分段常数 | energy |
| | `gaussian`（`surface.py:229`） | 截断前 C^∞，**3σR 截断处数值本身跳**，跳幅 e^{−9} ≈ 1.2e-4 | energy；force 只在不跨截断时成立（2.0 力测试已遇到） |
| | `srfm spl2`（`pb/surface_spline.py`） | C¹ | energy、force |
| | `srfm spl4` | C³ | energy、force、hvp（待 §6 的数值检查） |
| 离子项 | 线性 | C^∞ | 全部 |
| | 非线性，`_bexp` 在 \|qu\| = U = 30 处一阶延拓（`nonlinear_ions.py:45`） | G 为 C²，G‴ 在 U 处跳 | 全部，但 Hessian 在跨 U 处只连续；求解结果需报告 max\|qu\| |

**规则：** 某组合声明的最高阶导数，等于各组件光滑性的最小值。`hvp` 在 P0 只对 **spl4 电荷 + srfm spl4 表面** 声明。其他组合在构建 execution plan 时报"不支持"（总稿 §13.1），不退化成数值差分。

**2026-12-05 已处理（M06）：** APBS/2.0 的 spl4 七次多项式按单项式幂和求值，噪声达 2.2e-7（R=4）至 2.9e-6（w=0.1）。它与七次 smoothstep t⁴(35 − 84t + 70t² − 20t³) 是同一多项式，3.0 改为按 t 求值（`functional/surface.py`），模型不变，2.0 不改（`experiments/2026-12-05_jaxpbsa3_m06/README.md` §2）。

**风险（2026-12-05 M08 已测，不成立）：** `srfm spl4` 的连乘在 log 空间累加（`surface_spline.py` 文首第 1 条）。一阶导没问题；二阶导含 s″/s − (s′/s)²，s → 0⁺ 时数值可能不稳。M08 的第一项检查就是它，见 §6.3。

**非线性 PB 的延拓（总稿 §3.3"改性模型要有独立标识"）：** 现有 `_bexp` 延拓和 APBS ±85 截断，都作为模型参数 `exp_continuation=U` 写进模型标识。求解结果报告离子区 max|qu|（已有，`nonlinear_ions.py:147`）。max|qu| ≤ U 时，结果与精确指数模型相同；超过时，标识里写明是延拓模型。

## 4. M03 Functional IR：最小形态

### 4.1 不做的事

不造新的表达式语言，也不做符号微分。IR 就是一组 frozen dataclass 的项，每项提供一个 JAX 能量函数，lowering 把它们相加，得到 J(v; x, θ)。总稿 §4.1 已经这么写，这里只限定 P0 的范围。

### 4.2 P0 的项

| 项 | 能量密度（乘度量后求和） | 外部变量 | 现有实现 |
|---|---|---|---|
| `Source` | bᵀu，b = 4πl_B·S(R)q/h³ | R, q | `assign_density_bspline_vectorized`、`source_term` |
| `Dielectric` | −½ Σ ε_f (Δu)²/h² | ε_f(R, a, ε_in, ε_out, swin) | `pb/surface_spline.py`、`surface.build_maps(gauss=)` |
| `IonicLinear` | −½ κ̄² u² | κ̄²(R, a, c) | 同上 |
| `IonicNonlinear` | −κ̄² Σ_j s_j (bexp_int(−q_j u) − 1) | 同上 + 离子组成 | `nonlinear_ions.ion_G` |
| `Dirichlet` | 不是能量项，是 u = g(x) + v 的约束（g 显式依赖 x） | R, q | `forces._solvent_boundary`、`pb/boundary.py` |

### 4.3 lowering 产物

- `energy(v, x)`：上面各项之和。
- `residual(v, x)` = `jax.grad(energy, 0)`，可用解析 override：线性项用 `apply_operator`，非线性项用 `ion_f`。override 与 `jax.grad` 的一致性是 M03 的验收测试。
- `linearize(v, x)`：返回 matvec。线性模型就是 `apply_operator(·, ε, κ̄²)`；非线性模型把 κ̄² 换成 κ̄² f′(u)（与 `npbe_newton_ions` 的内层一致）。同时返回 Jacobi 对角和 MG 层级，交给 `pcg_solve`。
- `metadata`：对称正定（P0 全部模型都是，ε > 0、κ̄² f′ ≥ 0）、零模无（Dirichlet）、能力集合（按 §3 的表）。

### 4.4 验收

1. 对 P0 的 4 个模型组合（线性/非线性 × 零/非零边界），`jax.grad(energy)` 与解析残差在内点逐点一致，达到舍入级（fp64）。
2. 由 IR 构造的问题交给现有求解器，解与 `solve_state` / `npbe_newton_ions` 的迭代数相同，解差在舍入级。
3. IR 求出的 J* 在零边界线性问题上等于 `state_energy_volume_kT`；在 npbe 上等于 `npbe_energy_kT` 的 `total`。

## 5. M04/M06：求解状态与一阶导数

### 5.1 SolveResult

新类型放在 3.0 层，`PBSolution` 不改：

```python
class SolveResult(NamedTuple):
    u: Array
    status: Array          # int32 码, 见下
    iterations: Array
    relative_residual: Array   # 真残差 / ‖b·mask‖, 口径同 pcg_solve
    newton_steps: Array    # 线性时为 0 (不再用 iters 千位编码)
    max_abs_qu_ion: Array  # 非线性; 线性时 0
    grad_valid: Array      # bool
```

状态码从现有 `pcg_solve` 的退出条件直接映射（`solver.py:96-116`）：CONVERGED；MAX_ITER（预算用尽）；STAGNATED（外层"无进展"退出，总稿没列，这里加上，因为它和 MAX_ITER 的处理不同）；NONFINITE；NEWTON_LINESEARCH_FAIL（`good=False` 退出，`nonlinear_ions.py:141`）。`grad_valid = (status == CONVERGED)`。批量时逐样本给出，不把失败样本当成零误差（总稿 §6.4）。

### 5.2 力的两条路径

| 路径 | 做法 | 每次求解数（两态） | 适用 |
|---|---|---|---|
| 伴随（现有 `forces.py`） | `value_and_grad` 穿过 `custom_linear_solve` | 正向 2 + 转置 2 = 4 次 PCG | 任意能量观测量，包括 ½ρᵀu |
| 包络（新增） | 解出 v* 后，`jax.grad` 对 x 求 J(stop_gradient(v*), x) | 2 次 PCG | 能量取 J*（§2.3）时 |

- 包络路径的力与 APBS 的 qf/db/ib 公式是同一个东西（APBS 求力不做伴随）。2.0 的 `apbs/forces_ref.py` 可以直接作为对照。
- 包络路径的误差与残差成一阶关系：|ΔF| ≲ ‖∂r/∂x‖·‖v − v*‖。M06 的验收：(a) 两条路径与 fp64 中心差分三方比较；(b) 扫 PCG tol，确认包络路径的误差随残差线性下降。
- 省掉的转置求解能节省多少时间，**未测**，M06 用 2.0 的 S4 配体在 CPU 上测一次。

### 5.3 非零边界下的包络

g(x) 是 J 里的显式参数，J 只对内点 v 驻值，所以 dJ*/dx = ∂J/∂x 包含经过 g(x) 的贡献，包络照样成立。2.0 `calcforce comps` 拆出的 `bc` 分量，在 J* 定义下自动包含在内。½ρᵀu 定义下不成立，那条路继续走伴随。

### 5.4 P0 不需要 GMRES/MINRES

P0 的模型（线性、非线性 PB 的 Newton 线性化、HVP 内的约化求解）全是对称正定的 Dirichlet 问题，PCG 足够。MINRES/块消元只有 KKT（M11 QEq）需要，GMRES 只有非对称算符需要，P0 都没有。所以总稿 M04 的"PCG/GMRES/FFT/Multigrid"在 P0 收窄为：PCG + 现有 MG/Chebyshev/DST + 状态码；MINRES 移到 M11。**2026-12-05 M11 更正**：M11 的约束只是分组总电荷，用约束预条件投影 CG（零空间法，总稿 §6 表"MINRES 或块消元"的后者）更合适，因为它在零空间上遇到 pᵀKp ≤ 0 就能直接报告不稳定，MINRES 看不到这一点。所以 MINRES 没做。

## 6. M07/M08：非线性隐式微分与 HVP

### 6.1 M07 非线性 PB 的导数

- 正向：现有 `npbe_newton_ions`，不改。
- 能量 J* 与力：包络路径（§5.2）。非线性时 ½ρᵀu 不是自由能，所以只给 J*，无需伴随。
- 其他标量输出 L(u*)（如原子势、场采样）的梯度：伴随方程 (A + κ̄² f′(u*)) p = ∂L/∂u。算符对称正定，复用 `pcg_solve` 和以 κ̄² f′ 构造的 MG（同 Newton 内层）。实现方式：`jax.custom_vjp` 包装 Newton（总稿 §7.1 允许"经过验证的自定义隐式规则"）。前向模式另外写 `custom_jvp`：切线方程用同一算符解。只写 custom_vjp 的话，HVP 走不通（总稿 §7.1 已指出）。
- 验收：
  1. 弱场极限：电荷乘 t → 0 时，NPB 的 J* 与 LPB 的相对差按 O(t²) 下降（扫 t 测斜率）；
  2. 充电积分：J*(ρ) = ∫₀¹ ⟨ρ, u(tρ)⟩ dt（零边界、Gauss–Legendre 求积，点数加到结果稳定为止）；
  3. 力：与 fp64 中心差分一致，算例 ion/dipole（0.15 M 1:1、2:1 两种组成）；
  4. 对 L = 原子势的伴随梯度：与中心差分一致。

### 6.2 M08 约化 Hessian–向量积

对能量 U(x) = J(v*(x), x)，J 在 v 上是凹的（J_vv = −(A + κ̄² f′) 负定）：

H v_x = J_xx v_x − J_xv · (J_vv)⁻¹ · J_vx v_x

实现步骤（总稿 §7.2 的伪代码落到现有代码上）：

记 K = −J_vv = c·(A + κ̄² f′(u*))，c = h³/(4πl_B) 是 §2.1 的度量，则 H v_x = J_xx v_x + J_xv K⁻¹ J_vx v_x。

```text
b  = jvp(grad_v J, x; v_x)              # J_vx·v_x, 一次前向 AD (v 固定在 v*)
w  = PCG( A + κ̄² f'(u*), b ) / c        # K⁻¹b; 与 Newton 内层/伴随同一算符, 复用 MG
Hv = jvp(grad_x J, x; v_x)|_{v*}  +  vjp(grad_v J 对 x)(w)    # J_xx·v_x + J_xv·w
```

- 每个方向一次额外 PCG，不构造 3N×3N 矩阵。多方向用 `vmap` 或分块批量 RHS。
- 两态反应场：两态各做一次，相减。
- 只在 §3 的 spl4 + srfm spl4 组合上声明。

### 6.3 M08 验收顺序

1. **先查 srfm spl4 的二阶导是否数值可用**（§3 的风险）：对单原子、双原子的面介电，算 ∂²ε_f/∂R²，与 fp64 有限差分比，重点看 s → 0⁺ 的节点。不可用时，把 log 空间连乘换成直接连乘的可微版（只影响 3.0 新路径，不动 `pb/surface_spline.py`）。
2. HVP 与"力的中心差分"比较（用 M06 的力函数）。算例：ion、dipole、S4 配体取 4 个原子、33³–65³ 网格、fp64。
3. 小体系（2–3 原子、33³）显式组装 3N×3N Hessian（逐列 HVP 和逐列力差分各组装一次），检查对称性 ‖H − Hᵀ‖/‖H‖。
4. 参考对照：`jax.jvp(jax.grad(E))` 直接穿过 `solve_state_diff`（custom_linear_solve 有 JVP 规则），作为第三个参照。**能否跑通未测**：PCG 和 MG 预条件器作为闭包放在 solve 函数里，二次求导时可能报错。跑不通就记录报错原文，不作为必需项。

## 7. P1/P2（M10–M16）：前置条件与第一步

这几项都要等 P0 契约稳定。这里只写依赖和第一步，开工前各写细化稿。

| ID | 依赖 | 第一步 | 现有可复用 |
|---|---|---|---|
| M10 粒子 Ewald/PME（**2026-12-05 完成**，`experiments/2026-12-05_jaxpbsa3_m10/README.md`） | M01、M02 | 开放边界直接求和（O(N²) 分块）作参考；再做固定 FFT 形状的周期 PME。晶胞导数单列 | 分块库仑求和（`operator.py:94`）。~~spl4 映射作 PME 插值~~：实际用基数 B 样条 M_p（默认 p = 6）。APBS spl4 是非周期网格上的电荷分配，没有 PME 需要的 B 样条结构因子修正（计划 `docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-m10.md` §0） |
| M11 QEq / 诱导偶极（**2026-12-05 完成**，`experiments/2026-12-05_jaxpbsa3_m11/README.md`） | M03 的约束项、~~M04 加 MINRES~~ 投影 CG | 小体系稠密 KKT 参考，再上矩阵自由 | 线性 PB 联合复用 M06 包络梯度与 M12 `ResponseOperator` |
| M12 Green / 低秩响应（**2026-12-05 完成**：S4 配体原子基下不是低秩，几何感知复用不做，见 `experiments/2026-12-05_jaxpbsa3_m12/README.md`） | M06（线性固定几何） | K = Sᵀ M (G_s − G_r) S 的 matvec 就是"给电荷 → 两次 PCG → 回插"，现有代码已能算；先做随机 range finder + 独立探针误差 | 批处理 `pb/batch.py` 的多 RHS |
| M13 反演与参数路径（**2026-12-05 完成**，`experiments/2026-12-05_jaxpbsa3_m13/README.md`） | M06–M08 | 合成数据恢复电荷/半径；dU/dλ 用包络，d²U/dλ² 用 §6.2 | — |
| M14–M16 | 3.0.0 之后 | 不阻塞发布 | 三轴不等间距 2.0 已挂起（用户 2026-12-02 "先挂起来  暂时不做"），非均匀网格属 M16 |

## 8. 需要用户定的事

**2026-12-04 已定：D1–D4 全部按 Claude 建议执行。** 用户原话："D1 可以 然后 D2 同意 然后 可以 D3 可以 D4 可以"。即：公开 API 用 nm/kJ/mol（边界换算）；kT 沿用 `KT_TO_KCAL`；P0 光滑介电用现有 `srfm spl4`；新代码放 `jaxpbsa/functional/`、`autodiff/`、`engine/`，`pb/`、`apbs/` 不动。

| # | 问题 | 选项 | Claude 建议 |
|---|---|---|---|
| D1 | 3.0 公开 API 的单位 | (a) 总稿 §13.2 的 nm/kJ/mol，边界处换算；(b) 沿用内部 Å/kT/kcal | (a)，内部不变，只在 `Engine` 输入输出处换算 |
| D2 | 3.0 的 kT 常数 | (a) 沿用 `KT_TO_KCAL` = 0.5921868（对应 298.00 K，用户 2026-12-02 "先保持现状"）；(b) 3.0 层按 T 计算 R·T（298.15 K 时 0.592483） | (a)，保证与 2.0 和论文数值一致；温度作为显式参数后再议。(b) 会让 3.0 与 2.0 能量相差 5.0e-4（相对） |
| D3 | P0 的光滑介电模型 | (a) 用已有的 `srfm spl4`（C³，已对拍 APBS，已可微）；(b) 按总稿 §5.1 新做 C² quintic smoothstep | (a) 作 P0 默认；(b) 只在 §6.3 第 1 步发现 spl4 二阶导不可用时再做 |
| D4 | 3.0 代码放哪 | (a) 新建 `jaxpbsa/functional/`、`jaxpbsa/autodiff/`、`jaxpbsa/engine/` 三个子包，`pb/`、`apbs/` 原地不动、视作 operators/solvers/compat；(b) 按总稿 §14 全量目录搬家 | (a)。搬家会动 2.0 全部导入和测试，违反"现有的不动" |

§2.3 的能量定义（J* 为主、½ρᵀu 为兼容）和 §5.4 的 P0 不做 GMRES/MINRES，Claude 已定，用户可推翻。

## 9. 顺序与验收

```text
M00 基线 ─→ M01/M02 契约 ─→ M03 IR ─→ M06 包络力 ─→ M07 NPB 隐式 ─→ M08 HVP ─→ M05 解析测试 ─→ M09 API
                                     └→ M04 状态码（与 M03 并行）
```

M05（Born、介电球、Debye–Hückel 解析测试）放在 M08 之后。原因：2.0 已对拍 APBS，介电与反应场的实现已有保障；M05 的新增内容主要是物理偏差（平滑界面相对尖锐界面）的量化，不阻塞导数主线。

| ID | 交付 | 完成条件 |
|---|---|---|
| M00 | `docs/JAXPBSA_3_0_M00_BASELINE.md`：2.0 最终 commit、测试清单与通过数、golden 9 例数值、冻结问题集 19 例、profiling 基线（S4 整帧 48.53 ms 等，引用原文件）、§2.3 的边界功实测 | 181 CPU 上 2.0 相关测试按 STATE 列出的文件重跑一遍、通过数记录在案；GPU 基线引用 2.0 已有数字，不新测 |
| M01/M02 | `engine/system.py`（System PyTree）、算符契约、M 度量；转置测试 | 随机向量转置误差、`jax.grad(J)` ↔ `apply_operator` 一致性（实测定容差） |
| M03 | `functional/`：项、lowering、能力表 | §4.4 三条 |
| M04 | `SolveResult` 与状态码映射 | 失败注入：限迭代、NaN 输入、构造停滞，状态码正确且 `grad_valid=False` |
| M06 | 包络力路径 | §5.2 三方比较、残差线性律、S4 配体 CPU 计时（伴随 vs 包络） |
| M07 | NPB 隐式 VJP/JVP、NPB 力 | §6.1 四条 |
| M08 | `autodiff/hvp.py` | §6.3 1–3 必需，4 可选 |
| M05 | Born/介电球/DH 测试 | 网格加密与 swin → 0 外推后接近解析值；偏差按"离散 / 平滑"两项分开报告 |
| M09 | `Engine`、`capabilities()`、文档、基准 JSON | 总稿 §20 的最低成功定义逐条对应 |

**2026-12-05 状态：P0（M00–M09）完成**，进度与证据见 CHANGELOG 与各 `experiments/2026-12-0{4,5}_jaxpbsa3_*/README.md`；用法 `docs/JAXPBSA_3_0_USAGE.md`。§2.3 的能量定义已按 M05 修订。

每个里程碑开工前写细化计划（`docs/superpowers/plans/2026-xx-xx-jaxpbsa-3-0-<ID>.md`），格式同 2.0。

## 未确认（Claude 推断）

- `custom_linear_solve` 内含 while_loop 的 PCG 与 MG 闭包能否支持二阶前向模式：未测（§6.3 第 4 条）。M07 的 `implicit_solve` 一阶前向与反向已验证；M08 实测 `jax.jvp(jax.grad(·))` 穿过 `implicit_solve` 能跑通，与 HVP 差 ≤ 4.6e-14（2026-12-05）。穿过 2.0 `solve_state_diff` 的情况仍未测。
- ~~`srfm spl4` 的 log 空间连乘在 s → 0⁺ 处的二阶导数值稳定性~~ **已测（2026-12-05 M08）**：二阶导 vs 中心差分 1.6e-8（d2 = 108，最小表面因子 1.2e-11），稳定。
- ~~包络路径相对伴随路径的时间收益~~ **已测（2026-12-05 M06）**：S4 配体 97³ fp64 稳态 10.70 → 5.74 s（1.87×），精度与伴随相同。
- ~~J* 与 ½ρᵀu 在非零边界下的差值大小~~ **已测（2026-12-04 M00）**：单态、零盐、带电时 ion +0.11、S4 配体（−4 e）+1.18 kcal/mol，0.15 M 下 ≤ 0.005，中性体系为零（`docs/JAXPBSA_3_0_M00_BASELINE.md` §4）。两态差分后的残留未测。
- （2026-12-05 M07：未触发延拓的 NPB 零边界算例上，充电积分与 J* 相对差 6.1e-16，`experiments/2026-12-05_jaxpbsa3_m07/README.md`。）总稿 §3.3 的充电积分测试在 `_bexp` 延拓被触发时是否仍成立：只要延拓后的 G 与 f 一致，就应成立（G′ = f 由构造保证，`nonlinear_ions.py:54`），未测。
