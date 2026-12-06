# JAXPBSA 3.0
## Differentiable Molecular Electrostatics Library

> 设计规格 / Draft 0.1 · 2026-12-04  
> 范围：仅 JAXPBSA 自身。本文定义目标架构，不假定当前仓库已经实现任何新增接口。  
> 规范用词：MUST = 强制要求；SHOULD = 默认要求；MAY = 可选扩展。

## 0. Executive summary

JAXPBSA 3.0 将现有的分子静电计算能力扩展为独立的、以 JAX 为计算基础的可微分静电学库。它同时支持粒子静电、连续介质、介电响应、自洽极化及逆问题，统一提供能量、势、力、参数梯度、线性响应及 Hessian-vector product (HVP)。

3.0 的关键不是让迭代求解器可以被 AD 逐步展开，而是将物理问题写成离散一致的变分泛函或隐式残差方程，将求解、微分、物理响应和诊断统一为可组合的算符。

核心技术主线：

1. 统一静电泛函与约束系统的表示（Electrostatic Functional IR）。
2. Matrix-free 离散算符、预条件与 GPU 自洽求解。
3. 一阶及二阶隐式微分、约化 Hessian、KKT 响应。
4. 连续介质与粒子静电的一致电荷映射、介电边界微分、自能处理。
5. Green 算符、低秩响应、非局域静电学和可学习物理响应。
6. 严格的误差预算、精度政策、物理测试与性能回归。

原有 PBSA 接口作为稳定应用层保留；新核心不以 PBSA 分析为唯一入口。JAXPBSA 不依赖任何其他自研仓库。外部数值运行时依赖以 JAX/NumPy/SciPy 等通用基础设施为限，GPU 扩展和分布式功能均为可选依赖。

## 1. Scope and non-goals

### 1.1 3.0 功能范围

| 领域 | 3.0 能力 | 优先级 |
|---|---|---|
| 连续介质 | Poisson、LPB、NPB、反应场、光滑介电界面 | P0 |
| 数值核心 | FDM/FVM、矩阵自由算符、Krylov、多重网格、FFT | P0 |
| 微分 | energy/force、参数梯度、JVP/VJP、HVP、隐式约束响应 | P0 |
| 粒子静电 | Coulomb/Ewald、PME 类粒子网格、边界和自能修正 | P1 |
| 极化 | 电荷平衡、诱导偶极、可组合耦合块 | P1 |
| 静态响应 | Green 算符、低秩反应场、误差控制 | P1 |
| 逆问题 | 电荷、半径、介电参数和静态响应核反演 | P1 |
| 扩展模型 | 非局域介电、形状优化、频率响应 | P2 |
| 扩展后端 | 自定义 CUDA、分布式网格、AMR、BEM/FEM | P2 |

P0 为 3.0.0 发布门槛；P1 是 3.x 主要功能目标，可在验证完成时进入 3.0.0；P2 为实验功能，不应阻塞稳定版。

### 1.2 非目标

- 不开发通用分子动力学积分器、力场编辑器或轨迹调度系统。
- 不将所有偏微分方程强行抽象成同一正定线性算符。
- 不承诺任意 Python 函数都能自动编译成高性能 GPU kernel。
- 不把硬表面、重网格、邻域离散切换或分支选择伪装成全局光滑操作。
- 不把有限精度、有限网格、未收敛求解的结果标称为严格物理精确解。

## 2. Architecture

```mermaid
flowchart TD
    A[Public Python API / PBSA compatibility] --> B[System / Model / Boundary / Parameters]
    B --> C[Electrostatic Functional IR]
    C --> D[Variational Lowering and Constraints]
    D --> E[Discrete Operator Graph]
    E --> F[Equilibrium Solver]
    E --> G[Linearized Response / Adjoint]
    F --> H[Implicit Differentiation]
    G --> H
    H --> I[Energy / Force / HVP / Parameter Gradients]
    G --> J[Green Operators / Compression / Response]
    I --> K[Inverse Modeling / Applications]
    J --> K
    E --> L[JAX Runtime / GPU Kernels]
    F --> L
    G --> L
```

依赖方向必须单向：applications → engine → model/IR → operators/solvers → runtime。物理模块不得反向依赖应用层。模型定义与求解算法独立，求解器通过算符契约获得 matvec、残差、JVP、约束、内积与预条件器。

### 2.1 Architectural invariants

- 所有公开计算均可从纯函数式 API 调用；对象式 Engine 只是便捷包装。
- 运行时动态数据为 PyTree leaves；网格形状、边界类型、算符阶数等编译静态配置单独存放。
- 每个物理模型声明能量约定、边界条件、自由变量、约束、离散内积和支持的微分阶数。
- 每个算符声明 symmetry / definiteness / nullspace / locality / adjoint capability，不允许由求解器猜测。
- 数值解必须返回显式状态与残差；求解失败不得静默返回可用于训练的梯度。
- 默认无全局可变状态、无隐式随机数、无热路径 host callback、无隐式设备传输。

## 3. Mathematical foundations

### 3.1 统一约化泛函

外部变量 `x = (R, q, a, h, λ, θ)`：坐标、电荷、半径、晶胞、连续路径参数和模型参数。内部变量 `y = (φ, P, μ, q_ind, n_ion, ...)`：电势、极化场、诱导偶极、可变电荷、离子密度等。

定义物理自由能或驻值泛函 `F(x,y)` 以及约束 `c(x,y)=0`。对约束系统定义拉格朗日函数：

$$\mathcal L(x,y,\eta)=\mathcal F(x,y)+\eta^T c(x,y).$$

记 `z=(y,η)`，平衡由

$$r(x,z)=\partial_z\mathcal L(x,z)=0$$

给出。有效能量为

$$U(x)=\mathcal F(x,y^*(x)).$$

约束满足且分支光滑时，`U = L(x,z*)`；因此可以使用包络定理。驻值不必是所有变量上的极小值：电势的对偶表示通常是极大或鞍点；物理稳定性应在正确的原始变量或约化子空间内检验。

### 3.2 线性静电模型

采用有理化静电单位约定，在物理电势空间中：

$$A\phi=-\nabla\cdot(\epsilon\nabla\phi)+\alpha\phi=\rho.$$

正定性取决于介电系数、屏蔽、边界和规范约束。设离散系统使用与网格积分一致的内积，简写为

$$U=\frac12\langle\rho,A^{-1}\rho\rangle.$$

对于固定外加非齐次边界，需要根据所选热力学系综计入边界功，不能直接套用该式。周期 Poisson 的零模需要投影或规范固定；净电荷非零的周期体系必须明确中和背景与能量参考。

对偶驻值泛函：

$$\mathcal J[\phi]=\langle\rho,\phi\rangle-\frac12\langle\phi,A\phi\rangle.$$

当 A 为正定时，物理电势是 J 的极大点，J 的驻值为 U。求解器可最小化 -J，但不得把 -J 的值直接输出为物理能量。

### 3.3 非线性 Poisson–Boltzmann

对可达区域因子 `s_ion(r)`、体相浓度 `c_i`、离子电荷 `Q_i`，使用体相电中性、零电势参考的电解质模型：

$$\mathcal J[\phi]=\int\left[\rho\phi-\frac12\epsilon|\nabla\phi|^2-k_BT s_{ion}\sum_i c_i\left(e^{-\beta Q_i\phi}-1\right)\right]dV.$$

其驻值方程为

$$-\nabla\cdot(\epsilon\nabla\phi)=\rho+s_{ion}\sum_i Q_i c_i e^{-\beta Q_i\phi}.$$

对称 1:1 电解质时可归约成 sinh 形式。Newton 线性化的离散 Jacobian 应含正的局部离子响应项。指数项必须通过稳定的数值表达及全局化 Newton 步处理；不可随意 clip 电势或离子密度后仍声称求解原方程。若采用有限体积离子等改性模型，应提供独立泛函和模型标识。

非线性情况下，充电自由能不再普遍等于 `0.5 * q·φ`。以相同边界、盐库、参考态定义泛函差；或通过充电积分 `∫₀¹ ⟨ρ, φ(tρ)⟩ dt` 验证相对未充电体系的自由能。边界、电荷自能和空腔代价必须按所声明模型处理。

### 3.4 反应场与溶剂化

线性模型：

$$G_{rxn}=G_{solv}-G_{ref},\quad \Delta U=\frac12\langle\rho,G_{rxn}\rho\rangle.$$

solv/ref 必须共享可比较的电荷形状、位置映射、单位、规范和自能约定。网格不同则需经验证的共同空间映射或收敛外推，不允许直接相减不一致的电势。

输出拆分为 `direct`, `reaction`, `self`, `boundary`, `background`, `ionic`, `polarization` 等模型允许的分项；每项需定义独立物理意义与计数规则。不存在唯一通用的能量分解，不能跨模型混加同一电荷的相互作用。

### 3.5 粒子—网格离散与伴随

定义电荷扩散 S(R)、网格质量矩阵 M（均匀网格可为 ΔV I）。以 `rho = S(R) q` 定义密度，则回插电势 `φ_atom = Sᵀ M φ`。

$$U=\frac12 q^T S^T M A^{-1} S q.$$

对于一致自伴随 A，该表达保证原子空间响应对称。坐标力需要对 S、介电算符、边界和自能的全部依赖求导；不得仅回插网格电场而忽略能量离散化的导数。若直接法和网格法组合，采用显式 Ewald split 或其他互补核分解。

## 4. Functional IR and variational lowering

### 4.1 IR 不是另一套通用编程语言

采用 typed dataclasses + PyTree + 受约束的 functional terms。IR 表达物理语义，而 JAX tracing 处理数组级计算。

```python
@dataclass(frozen=True)
class VariableSpec:
    name: str
    space: str                 # particle / scalar_grid / vector_grid
    shape: tuple[int, ...]
    role: str                  # external / stationary / multiplier
    unit: str
    gauge: str | None = None

class FunctionalTerm(Protocol):
    def energy(self, x, y, context): ...
    def residual(self, x, y, context): ...  # optional analytic override
    def linearize(self, x, y, context): ... # optional structured override
    def capabilities(self): ...
```

上述为目标协议；具体 PyTree 注册、类型别名及静态元数据布局在实现时确定。`energy` 为物理项的唯一参考定义；手写 residual、JVP、VJP 必须与其通过数值测试对齐。也允许 residual-only 模型，但不得自动宣称它有能量泛函、保守力或对称 Hessian。

### 4.2 Lowering pipeline

1. 验证变量空间、单位、边界、约束和相互作用计数。
2. 构造离散能量 / 残差表达；生成约束投影或 KKT 块。
3. 提供 `matvec`, `rmatvec`, `jvp`, `vjp`, `diag`（可选）以及可用的块结构。
4. 确定算符对称性、零模、求解器候选和预条件器接口。
5. 生成平衡求解、线性化、伴随和约化导数的 execution plan。
6. 编译并缓存与静态布局相关的计算；数值参数和坐标保持动态。

### 4.3 Operator contract

```python
class LinearOperator(Protocol):
    def matvec(self, v): ...
    def rmatvec(self, v): ...    # Euclidean coordinate transpose
    def project(self, v): ...   # gauge / constraint subspace
    def inner(self, u, v): ...   # physical discrete metric
    @property
    def metadata(self): ...
```

在非欧氏离散度量下，物理伴随 `A† = M⁻¹ Aᵀ M` 与坐标转置 `Aᵀ` 必须区分。JAX VJP 和 transpose solver 使用坐标转置约定；物理算符通过度量变换或规范化坐标实现一致性。不得把 M-自伴随误报成普通矩阵对称。

## 5. Geometry, dielectric and shape differentiation

### 5.1 光滑介电界面

对原子中心 R_i、半径 a_i 构造距离场 `d_i(r)=|r−R_i|−a_i`。支持稳定的 soft-min 联合距离与紧支撑平滑占据函数两种策略。建议首先提供 C² 连续的 quintic smoothstep，并将平滑宽度 δ 作为显式物理/数值参数。

$$\epsilon(r)=\epsilon_{in}+(\epsilon_{out}-\epsilon_{in})s(d(r)/\delta).$$

软最小会产生重叠偏置；需要记录平滑尺度与几何偏差。原子中心距离的不可微点需采用可微正则化或直接构造在中心区域恒定的占据函数。高阶导数只能在实际具备相应光滑性的布局内保证。

- 介电场与离子可达场分离；探针半径、Stern 层和离子排斥距离各自独立。
- 支持标量正介电系数与对称正定张量介电；张量优先用 Cholesky 或有界谱参数化。
- 网格面系数采用守恒通量离散；谐均值适用于标量、面法向跳跃模型，张量情形使用相容离散。
- 输出介电边界力、充电力、自能修正及其总和；所有分项以相同离散能量为准。

### 5.2 可微形状操作

固定网格内支持 `∂U/∂R`, `∂U/∂a`, `∂U/∂δ` 与介电系数灵敏度。对于网格原点、盒子形状或晶胞变化，必须包含 Jacobian、度量和边界贡献。AMR 重网格、表面拓扑变化等离散事件默认为 stop-gradient，并暴露事件标志；连续形状导数不能跨这些事件无条件使用。

### 5.3 原子与网格数据结构

- `positions[N,3]`, `charges[N]`, `radii[N]`, `atom_mask[N]`。
- `grid_shape`, `origin[3]`, `cell[3,3]`, `boundary`。
- `phi[nx,ny,nz]`, `rho[nx,ny,nz]`, `eps_face[3,...]`；非均匀网格另有体积/面积度量。
- padding 保持 JIT 形状稳定；无效槽位必须在求解、归约和导数中掩蔽。
- 电荷映射使用具有足够光滑度的 B-spline 或经过验证的核；HVP 模式要求至少 C² 能量。

## 6. Discretization and numerical solvers

### 6.1 离散化

首选 cell-centered FVM / 相容 FDM，支持均匀 Cartesian 网格；通过 face flux 构造离散散度与梯度。使用 `A = D† ε D + α` 形式表达能量一致的离散算符，其中 D 为梯度，D† 为其度量伴随。

P0：二阶守恒格式、Dirichlet/周期/规范化 Neumann 支持，以及清晰的有限盒边界误差诊断。高阶 stencil、非均匀网格、FEM/BEM、AMR 作为独立可插拔 discretization，不污染核心接口。

### 6.2 Solver dispatch

| 条件 | 首选算法 |
|---|---|
| 对称正定或规范投影后正定 | PCG |
| 对称不定 / KKT | MINRES 或块消元（满足相应条件） |
| 一般非对称算符 | GMRES / FGMRES |
| 常系数周期网格 | FFT 直接逆或预条件 |
| 非线性 PB | Damped Newton–Krylov + globalization |
| 极化或电荷平衡 | Schur complement / block Krylov / SCF |

迭代过程使用 `lax.while_loop` 或等价已编译控制流。停止条件同时支持绝对与相对残差；约束、规范、能量变化、线搜索状态独立诊断。SCF mixing/Anderson 为可选加速，不能替代收敛判据。

### 6.3 Multigrid

- 几何多重网格 V-cycle 优先；支持 Jacobi/Chebyshev smoothing、限制、延拓和 coarse solve。
- 对强介电跳跃，比较 rediscretization 与 Galerkin coarse operator；用物理误差和迭代数选择默认。
- 若作为 PCG 预条件器，必须验证线性、对称性与正定性；可变预条件器改走兼容求解器。
- 层级、粗化策略和静态 layout 在编译计划建立时确定；动态系数随体系更新。

### 6.4 SolveResult

`solution`, `converged`, `status_code`, `iterations`, `residual_norm`, `relative_residual`, `constraint_violation`, `gauge_error`, `energy`, `precision_info`。

状态码至少区分 CONVERGED / MAX_ITER / BREAKDOWN / NONFINITE / INVALID_MODEL / CONSTRAINT_FAILURE。JIT 内返回数值状态；外层 strict 模式在失败时抛出异常。训练批次使用显式失败掩码，不允许把失败样本当成零误差。

## 7. Implicit differentiation engine

### 7.1 通用隐式残差

设 `r(x,z*)=0`，`J = ∂r/∂z`。假设局部可微且规范/约束处理后 J 可逆。

正向敏感度：

$$J\dot z=-r_x\dot x.$$

对标量输出 `L(x,z*)`，伴随方程：

$$J^T p=L_z^T,$$

$$\frac{dL}{dx}=L_x-p^T r_x.$$

线性问题优先基于 `jax.lax.custom_linear_solve`；非线性根可由 `jax.lax.custom_root` 或经过验证的自定义隐式规则实现。`custom_vjp` 不能被默认视为支持前向模式；需要 JVP/HVP 的路径应采用兼容的 custom JVP 或可组合的隐式算符。禁止把全部迭代历史作为主要反向图。

### 7.2 能量梯度及约化 Hessian

在驻值与约束满足时：

$$U_x=\mathcal L_x.$$

进一步：

$$H_{eff}=\mathcal L_{xx}-\mathcal L_{xz}\mathcal L_{zz}^{-1}\mathcal L_{zx}.$$

矩阵自由 HVP：

```text
b = L_zx @ v          # mixed derivative via JVP
w = solve(L_zz, b)    # projected/KKT linearized solve
Hv = L_xx @ v - L_xz @ w
```

不构造 N×N 或 3N×3N 稠密矩阵。允许小体系显式 Hessian 作为参考验证。对于一般 residual-only 模型，采用残差隐式微分而非上述能量 Schur 公式。

重要：一阶包络导数可在内部变量上停止反传，但简单对该实现再求导会丢失自洽响应项。HVP 必须有显式约化 Hessian 规则，或保留正确的隐式微分路径。不能宣称 `jax.grad(jax.grad(...))` 对所有后端自动正确。

### 7.3 误差与导数可靠性

前向、伴随、切线求解分别设置容差和预算。有限残差下包络定理只近似成立。对线性问题 `e=A⁻¹r`，若有可信下谱界可给出误差上界；否则标记为经验估计。输出 primal/adjoint 残差、梯度有效标志和精度警告。病态、分支不唯一或 Jacobian 奇异的体系必须提供明确诊断，不输出虚假精确导数。

## 8. Electrostatics and polarization models

### 8.1 Particle electrostatics

实现 open-boundary Coulomb 参考、周期 Ewald 参考及粒子网格 FFT 后端。模型明确近程核、倒空间核、自相互作用、净电荷背景、k=0 模式、边界表面项及晶胞导数。实空间列表的容量溢出必须显式报告，周期镜像和 exclusions 需要与倒空间修正一致。

对变化晶胞，FFT 的 reciprocal vectors 和 real-space volume 由动态晶胞生成；固定 FFT 形状下可微，网格重选为离散事件。不能将周期背景能量当成所有实验系综下唯一的有限尺寸修正。

### 8.2 QEq 与诱导偶极

示例电荷平衡泛函：

$$F(q)=\chi^Tq+\frac12q^THq,\quad Cq=Q.$$

KKT 系统：

$$\begin{bmatrix}H&C^T\\C&0\end{bmatrix}\begin{bmatrix}q\\\eta\end{bmatrix}=\begin{bmatrix}-\chi\\Q\end{bmatrix}.$$

要求 H 在约束零空间上稳定；支持分子级电荷约束，避免非物理长程电荷转移。诱导偶极能示例：

$$F(\mu)=\frac12\mu^T(\alpha^{-1}-T)\mu-\mu^TE_{perm}.$$

短程阻尼及稳定性检查为强制要求；发现 polarization catastrophe 时必须报错或采用显式声明的稳定化模型，而不是隐藏截断。

### 8.3 联合求解

将介电场、诱导偶极、电荷平衡表示成分块残差系统，交叉耦合从同一泛函导出，保证互易性与能量不重复计算。对偶电势变量允许鞍点；选择 monolithic KKT 或 block Schur 求解。每个模型必须声明被积分消除的自由度与显式自由度，避免同一溶剂极化被计算两次。

## 9. Response operator and reduced-order electrostatics

### 9.1 静态响应

线性固定几何下，原子空间反应场响应：

$$K=S^T M(G_{solv}-G_{ref})S.$$

提供 `apply(v)`, `transpose_apply(v)`, `bilinear(u,v)`, `diagonal_estimate(key)`, `solve_response(rhs)`。`q` 变化时可复用 K；若几何、介电模型、网格、边界、盐度等发生变化，必须重新验证或失效缓存。非线性模型提供工作点处的微分响应而非全局固定 K。

### 9.2 低秩近似

对称响应使用 randomized range finder / Lanczos / Rayleigh–Ritz，构造 `K≈V B Vᵀ`；B 可为带符号的小型矩阵。反应场差算符不应默认正定。支持 block RHS 与自适应 rank；同时记录近似残差和训练/验证探针。

若存在可信算符范数上界：

$$|\Delta U|\le\tfrac12\|K-\tilde K\|_2\|q\|^2.$$

随机探针估计不自动等价于确定性上界；必须区分 certified bound 与 estimated error。能量误差不能直接保证力误差。坐标梯度模式需要可微压缩或包含基底变化的导数；冻结基底仅允许作为受控近似，并独立验证。

### 9.3 Geometry-aware reuse

几何发生小扰动时，以旧子空间 warm-start 新响应求解。通过残差监测、谱漂移和独立探针决定 refresh；禁止只以 RMSD 作为缓存有效性的依据。编译缓存与物理响应缓存分离。

## 10. Nonlocal dielectric and dynamic response (experimental)

### 10.1 静态非局域模型

以极化 P 为原始变量，定义其内禀代价：

$$F_{pol}[P]=\tfrac12\langle P,\chi^{-1}P\rangle+F_{nl}[P].$$

与静电相互作用通过总电荷 `rho_tot = rho_free − div(P)` 及一致的 Coulomb 能耦合。局域近似、非局域核和非线性极化共享变量空间但保持物理参数独立。

均匀各向同性介质优先在 Fourier 空间定义纵向/横向投影。静态 χ 在有效子空间内须自伴随且半正定；可用有界正谱函数、低秩核或正定算符参数化。χ 的零空间采用投影/伪逆或替代变量，禁止直接求逆。

非均匀介质使用对称核 `χ(r,r')`，通过局域权重包络或辅助场 PDE 逼近。需检验界面、非局域边界条件和电荷守恒。

### 10.2 动态响应

仅实验接口提供 `chi(k,ω)` / `response_frequency(ω)`。可由因果 Debye 多极点模型起步；例如在 `e^{-iωt}` 约定下：

$$\chi(\omega)=\chi_\infty+\sum_m\frac{\Delta\chi_m}{1-i\omega\tau_m},\qquad \tau_m>0,\ \Delta\chi_m\succeq0.$$

约束因果性、被动性、Kramers–Kronig 一致性；频域算符一般为复数非 Hermitian，使用匹配的转置/共轭和微分约定。耗散响应不是平衡能量 Hessian，不得把复响应直接代入保守力接口。若将来提供时间域辅助变量，需独立验证能量耗散与平衡涨落关系。

## 11. Inverse modeling and learning

目标函数可组合参考能量、力、静电势、溶剂化能与响应数据：

$$\mathcal J(\theta)=w_E L_E+w_F L_F+w_\phi L_\phi+w_K L_K+\mathcal R(\theta).$$

- 电荷参数通过投影或约束层确保总电荷；介电和极化率采用正值/SPD 参数化。
- 参考电势使用一致规范、单位和屏蔽模型；不同数据集的绝对参考常数需对齐。
- 力匹配对模型参数的梯度涉及混合二阶导数，必须经过 HVP/adjoint 验证。
- 训练、验证、测试按分子或体系拆分；不得把同一轨迹相邻帧随机拆分当作泛化测试。
- 提供参数可辨识性分析（Gauss–Newton HVP、敏感度 SVD）、正则化、诊断和可重复的优化状态。
- 不在核心中硬绑定任何优化器；提供纯 `loss_and_grad`、`hvp`、batch 和约束变换接口。

## 12. Continuous parameter paths and free-energy interfaces

支持 `q(λ)`, `ε(λ)`, `radii(λ)`, `model_params(λ)` 等平滑路径，并给出 `U(λ)`, `dU/dλ`, `d²U/dλ²`, mixed derivatives。路径可组成多维参数向量，提供电荷守恒与端点约束。

区分固定构象的静电导数与热力学系综自由能导数。对于无 λ 依赖测度的正则系综：

$$\frac{dF}{d\lambda}=\langle\partial_\lambda U\rangle_\lambda,$$

$$\frac{d^2F}{d\lambda^2}=\langle\partial_\lambda^2 U\rangle_\lambda-\beta\operatorname{Var}_\lambda(\partial_\lambda U).$$

多维路径热力学度量可由充分采样的 `β² Cov(∂_i U,∂_j U)` 估计；固定构象 HVP 不等于该度量。库仅提供静电计算、导数和已输入样本的统计辅助工具，不将单点反应场能量冒充完整分子自由能。

## 13. Public API

稳定 API 采用不可变配置和可组合纯函数。以下代码为目标接口示例，不代表已存在的实现。

```python
import jax
import jaxpbsa as jp

system = jp.System(
    positions=R, charges=q, radii=a, cell=cell,
    atom_mask=mask,
)
grid = jp.Grid(shape=(128, 128, 128), origin=origin, cell=cell)
model = jp.models.NonlinearPB(
    dielectric=jp.dielectric.SmoothInterface(eps_in=2.0, eps_out=78.4),
    electrolyte=jp.electrolyte.SymmetricSalt(concentration_molar=0.15),
)
engine = jp.Engine(
    model=model,
    grid=grid,
    boundary=jp.boundary.Dirichlet(),
    solver=jp.solvers.NewtonKrylov(),
    precision=jp.precision.Mixed(),
)
result = engine.solve(system)
energy = engine.energy(system)
forces = engine.forces(system)
response = engine.response(system)
hv = engine.hvp(system, tangent=jp.Tangent(positions=v)).positions
```

对坐标的纯函数式调用：

```python
def energy_at_positions(R):
    return engine.energy(system.replace(positions=R))

force_fn = jax.jit(lambda R: -jax.grad(energy_at_positions)(R))
force = force_fn(R)
```

`jax.jvp(jax.grad(...))` 仅在声明支持二阶 AD 的模型/后端组合下承诺正确性；显式 `engine.hvp` 是所有已验收二阶能力的稳定入口。

### 13.1 Capability matrix

每个 Engine 暴露 `capabilities()`，声明 `energy`, `forces`, `parameter_grad`, `jvp`, `vjp`, `hvp`, `batched`, `periodic`, `distributed` 等布尔能力或限制说明。未支持的导数在构建 execution plan 时失败，而不是在运行中回退为无提示的数值差分。

### 13.2 Result and unit policy

推荐公共接口默认分子模拟单位：nm、e、kJ/mol、K；离子浓度参数带 `_molar` 显式名称。内部采用声明的统一无量纲或物理单位，集中转换介电常数、Coulomb 常数、kBT、浓度及体积。旧接口的单位按实际原规范兼容，不擅自更改。返回结果包含单位元数据；`energy` 默认只返回标量数组，诊断由 `solve` / `evaluate` 返回结构化结果。

## 14. Proposed repository layout

```text
jaxpbsa/
  __init__.py
  _version.py
  core/                 # System, Grid, Boundary, units, PyTree, metadata
  functional/           # variables, terms, constraints, IR, lowering
  operators/            # linear/nonlinear contracts, blocks, composition
  geometry/             # distances, occupancy, atom-grid mapping, masks
  dielectric/           # scalar/tensor/local/nonlocal fields
  electrolyte/          # LPB/NPB, accessibility, ionic models
  discretization/       # FDM/FVM, metrics, boundary stencils
  solvers/              # CG, GMRES, MINRES, Newton, SCF, block methods
  preconditioners/      # multigrid, FFT, diagonal, block
  autodiff/             # implicit solve, adjoint, tangent, HVP, KKT
  models/               # Poisson, PB, particle, coupled electrostatics
  particle/             # direct, Ewald, mesh, exclusions, corrections
  polarization/         # QEq, dipoles, damping, stability
  response/             # Green, reaction, low-rank, frequency
  inverse/              # losses, constraints, fitting, identifiability
  paths/                # parameter paths and ensemble statistics
  runtime/              # compilation, precision, devices, sharding, FFI
  diagnostics/          # residuals, error budgets, conservation
  engine/               # execution plans, public evaluate/solve API
  applications/         # PBSA and analysis
  compat/               # legacy APIs and file adapters
  experimental/         # non-stable research functionality

tests/
  unit/
  manufactured/
  physics/
  derivatives/
  regression/
  performance/
benchmarks/
examples/
docs/
```

这是逻辑模块边界而不是强制一次建齐的目录列表。先按 M00 审计结果重用现有实现，再在必要处新增；禁止为满足目录规模而复制代码或引入空壳模块。

## 15. GPU runtime and performance policy

### 15.1 JAX execution

- `jit` 负责静态布局的端到端编译；使用 `vmap` 或分块批量求解处理多构象、多电荷 RHS 和灵敏度方向。
- 编译键包含网格形状、模型类型、边界类型、dtype、stencil 及执行布局，不包含逐帧坐标或电荷数值。
- 批量收敛采用 per-sample residual 与 active mask；避免某个坏样本让整个批次无条件跑满迭代，同时保证所有样本的失败状态可见。
- 不默认 materialize 大型稠密算符或每一步残差历史；诊断历史为可选固定容量缓冲区。
- GPU 热路径无 Python 循环驱动的逐迭代 dispatch、无 `.item()` / NumPy 转换等同步操作；边界 I/O 和最终诊断回传除外。

### 15.2 Memory budget

均匀网格使用 FP32 时，一个 256³ 标量场约为 64 MiB，512³ 约为 512 MiB；多重网格层级和 Krylov 向量会成倍放大占用。GMRES restart 应按显存预算选择，不得只按迭代次数设计。

优先以 stencil 算子和融合归约减少中间数组。低阶参考实现先获得正确性，再逐步引入算符融合、batched FFT、自定义 CUDA/FFI。自定义 kernel 必须有 JAX 参考后端，并通过数值及 AD 等价测试；若尚未实现某阶微分，必须在能力矩阵中明确标注。

### 15.3 Precision

| 模式 | 设计目标 |
|---|---|
| Reference64 | FP64 全路径；用于基准、误差分析和梯度检查 |
| Mixed | FP32 主场与算符，关键归约、残差校验和迭代修正使用 FP64 或经验证的补偿策略 |
| Fast32 | FP32 快速模式；仅在满足预设误差预算时使用 |

运行时必须检测 JAX x64 配置，不能把实际被截断为 FP32 的计算标成 FP64。精度提升不可自动修复网格截断误差和病态算符。对高介电反差、小能量差、大电荷及低秩响应分别建立精度测试。

### 15.4 Distributed execution (P2)

- 多构象和多 RHS 优先数据并行；单大网格才采用空间分片。
- 空间分片定义 halo、边界交换与全局内积；跨设备 stencil 与单设备参考结果一致。
- FFT 后端记录 all-to-all 和分布式变换开销；不承诺任意设备拓扑均有加速。
- 伴随与 HVP 遵循相同的布局和通信契约；编译、通信和求解时间分开计量。

## 16. Validation and acceptance criteria

以下阈值是建议的首轮工程验收门槛，不是已经实测的性能或精度。测试配置应记录网格、温度、介电常数、边界、电荷模型、随机种子、精度和求解容差。

### 16.1 Physics tests

| 测试 | 验证对象 | 验收方式 |
|---|---|---|
| Manufactured Poisson solution | stencil、边界、通量 | 光滑解的二阶空间收敛，目标观测阶 ≥1.8 |
| Coulomb / Gaussian charge | 电荷扩散、自能、单位 | 对照同核解析或高精度积分，网格加密收敛 |
| Born ion | 反应场、介电边界 | 在尖锐球界面极限下接近解析 Born 能；先分离平滑界面偏差 |
| Debye–Hückel | LPB | 对照匹配电荷核与边界的解析解 |
| NPB weak-field limit | 非线性项 | 电势变小时趋近 LPB；充电积分与泛函差一致 |
| Dielectric slab / sphere | 边界通量与极化 | 对照解析或独立高精度数值解 |
| Periodic neutral system | 零模、周期性 | 平移及规范测试；能量与电势定义一致 |
| Periodic charged system | 背景、自能 | 明确修正方案并对照同约定参考 |
| QEq constrained system | 电荷守恒 | KKT 残差及约束误差达容差 |
| Induced dipoles | 极化与稳定性 | 对照小体系稠密解，异常体系触发诊断 |

连续平移或旋转不变性在有限 Cartesian 网格上通常只是近似性质，应测量 egg-box effect 并随网格细化收敛；不能要求有限网格严格旋转不变。

### 16.2 Derivative tests

- 算符转置：随机向量检验 `uᵀAv = (Aᵀu)ᵀv`；Reference64 小体系归一化误差目标 ≤ 1e-10。
- 离散能量—力：固定网格、光滑模型、收敛求解，用多步长中心差分做方向导数检查。Reference64 目标相对误差 ≤ 1e-5；接近零导数时使用带单位的绝对容差。
- 隐式 JVP/VJP：小体系对照稠密参考和未截断的高精度线性求解，方向导数相对误差目标 ≤ 1e-6。
- HVP：对照梯度中心差分及小体系稠密 Hessian，目标相对误差 ≤ 1e-4；双线性对称性目标 ≤ 1e-6（对确有光滑能量的模型）。
- 参数梯度：逐类检验电荷、半径、介电、盐浓度、晶胞与连续路径参数；对离散变化单独测试事件标记。
- 失败注入：限制迭代步、构造奇异算符及非有限输入，确认失败不会产生被标记为有效的能量梯度。

具体相对误差门槛只适用于经过条件数检查、参考解可靠且不接近零的测试。真实生物分子体系必须另行报告绝对误差、离散收敛和物理模型偏差。

### 16.3 Regression and benchmarks

每个正式发布保留固定小、中、大测试体系，输出 machine-readable JSON/CSV 与可重复运行配置。记录 cold compile、warm solve、energy+force、HVP、batch RHS、峰值显存、求解迭代和最终残差。GPU 计时必须显式等待设备完成，排除异步 dispatch 造成的假加速。

性能门槛采用相同硬件、相同精度/残差的历史基线。建议超过 10% 的稳定性能退化触发复查，而非把任意加速倍数写成发布承诺。区分算法加速、GPU kernel 加速和减少求解精度造成的表面加速。

### 16.4 Error budget

`ErrorReport` 分离：网格离散误差、有限计算域误差、电荷映射/平滑边界偏差、primal residual、adjoint residual、浮点误差、低秩近似误差。能证明上界的项目返回 bound；只能估计的项目返回 estimate 与方法。避免将不同来源的误差在缺乏依据时按独立随机误差合成。

## 17. Implementation roadmap

| ID | 优先级 | 内容 | Exit criteria |
|---|---|---|---|
| M00 | P0 | 审计现有代码、旧 API、依赖、数值基线 | 旧接口回归与现有性能基线冻结 |
| M01 | P0 | System/Grid/Units/PyTree/Boundary/状态契约 | CPU/GPU、padding、单位和静态配置测试 |
| M02 | P0 | 离散算符与粒子—网格伴随 | manufactured tests、转置和守恒通过 |
| M03 | P0 | Functional IR、约束、lowering | 至少 Poisson/LPB 可由统一 IR 构造 |
| M04 | P0 | PCG/GMRES/FFT/Multigrid | 残差、失败状态、预条件器性质测试 |
| M05 | P0 | 光滑介电与反应场 | Born、介电界面和自能参考测试 |
| M06 | P0 | 线性 implicit JVP/VJP、能量与力 | 梯度、伴随、旧 PBSA 回归通过 |
| M07 | P0 | 非线性 PB、全局化 Newton–Krylov | 弱场极限、充电积分、非线性收敛 |
| M08 | P0 | 高阶隐式微分、KKT、HVP | 稠密参考、混合导数、约化 Hessian 通过 |
| M09 | P0 | 发布 API、诊断、GPU 精度及兼容层 | P0 功能文档、benchmark、CI 全通过 |
| M10 | P1 | 粒子 Ewald/PME 类后端 | 周期/背景/排除/晶胞梯度测试 |
| M11 | P1 | QEq、诱导偶极、联合块算符 | 约束、极化稳定性、耦合互易性 |
| M12 | P1 | Green/反应场响应与低秩压缩 | 对称性、独立误差探针、缓存失效测试 |
| M13 | P1 | 参数反演、连续参数路径 | 合成参数恢复、梯度及统计公式测试 |
| M14 | P2 | 非局域介电、张量响应、形状扩展 | 正定性、界面条件、局域极限测试 |
| M15 | P2 | 动态/频率响应 | 因果性、被动性、静态极限测试 |
| M16 | P2 | CUDA/FFI、分布式和高级离散 | 参考等价、AD、显存及强/弱扩展测试 |

依赖关系：M00→M01→M02；M02→M03/M04；M03/M04→M05/M06；M05/M06→M07；M06/M07→M08；P0 完成后 M09 发布。M10–M13 可独立推进但必须复用已稳定的核心契约。M14–M16 不阻塞 3.0.0。

任何 milestone 只有代码、测试、文档和可复现数据同时具备才视为完成。若现有实现已满足某项验收，不需要重写。不得用 placeholder、mock 数值或未验证的 fallback 冒充功能完成。

## 18. Migration, release and governance

- M00 首先调查真实 package layout、既有数值约定、调用接口及测试；本设计没有假定其当前具体实现。
- 旧 PBSA 用户通过兼容层继续调用原有功能，公开 API 的破坏性变更需有 migration guide 与明确版本说明。
- 核心库不要求 GPU 才能安装；CPU reference 是正确性基线，GPU backend 是主要性能路径。
- `experimental` 接口与稳定 API 隔离。新物理模型必须具备独立公式说明、假设、能量约定和测试。
- 许可证沿用仓库当前已确认的许可证；新增依赖与代码须记录来源并检查兼容性，不在本规格擅自变更许可证。
- 固定依赖支持矩阵，发布 wheel / source distribution，提供可复现最小示例。

## 19. Principal research deliverables

1. **Variational electrostatic differentiation:** 在统一离散泛函下将能量、力与高阶自洽响应结合，并验证能量—力一致性及误差传播。
2. **Matrix-free relaxed electrostatic Hessian:** 通过结构化隐式求解和 Schur complement 计算高阶响应，量化显存、求解成本与精度。
3. **Adaptive reduced-order reaction field:** 固定几何与缓慢变化几何下的响应算符压缩及误差控制，区分能量与导数误差。
4. **Learnable nonlocal dielectric response:** 具有稳定性、对称性约束的响应模型及参数反演，作为后续实验性研究方向。

上述是研究假设与开发目标，不是已确认的文献首创声明。正式论文需要独立文献调研、对照方法及实验验证。

## 20. Definition of done

JAXPBSA 3.0.0 的最低成功定义是：一个用户可以独立构造 Poisson / LPB / NPB 模型，在 CPU 或 GPU 上获得收敛的静电势和反应场能量，在声明支持的参数和坐标上获得与同一离散泛函一致的力、梯度和 HVP，并查看求解与微分可靠性；原有 PBSA 工作流仍可运行。

最终 3.x 目标则是将粒子静电、连续介质、自洽极化、静态及非局域响应、逆问题统一到这些接口中。扩展必须服从物理语义、离散一致性和误差契约，而不是单纯扩大模块数量。

**JAXPBSA 3.0 = Variational Electrostatics + Implicit Differentiation + Matrix-free Response + GPU-native Scientific Computing.**
