# JAXPBSA 2.0 张量化 Poisson–Boltzmann 求解器设计

2026-12-01 · 设计初稿

JAXPBSA 2.0 把已有的规则网格 PB 实现提升成独立求解器。用户可以从 PQR 或受支持的 APBS 输入得到电势场和能量，也可以直接传入 JAX 数组。现有 MM/PBSA 和 OpenMM 工作流调用同一个 PB 核心。JAX 实现定义张量算子的数学行为，APBS 用于检验所声明的兼容行为，原生 CUDA 加速经过 profiling 确认的热点。

## 现有底座与第一处重构

| 现有实现 | 2.0 的用法 |
| --- | --- |
| [网格与电荷映射](../jaxpbsa/pb/grid.py)、[scatter 与势插值](../jaxpbsa/pb/charges.py) | 沿用规则网格、三线性分配和共用插值权重。为独立输入校验格点和电荷分配的完整支撑。 |
| [表面和介电图](../jaxpbsa/pb/surface.py)、[stencil 与边界](../jaxpbsa/pb/operator.py) | 让电荷密度、三个面介电场、离子系数和边界都可独立构造、检查和注入。现有 binary、fraction、Gaussian 系列继续作为现有 JAXPBSA 模型。 |
| [PCG](../jaxpbsa/pb/solver.py)、[多重网格](../jaxpbsa/pb/multigrid.py)、[DST](../jaxpbsa/pb/dst.py) | 复用 Jacobi 与多重网格预条件的 PCG。均匀介电、无盐、规则网格的参考方程保留 DST 直接解。 |
| [能量和工作流](../jaxpbsa/pb/energy.py) | 从 `make_frame_solver` 理出单态求解。现有逐帧暖启动、参考势复用和 C/R/L 能量组合由原入口调用同一个核心。 |

`make_frame_solver(return_potential=True)` 已经能返回溶剂势，但内部仍执行参考态求解和能量归约。只需要电势的调用应只求指定的一态。溶剂化能由溶剂态、参考态及相应的能量定义组合。这个拆分让网格、电荷与边界能逐项对拍，也使新增 CUDA 算子有明确的替换位置。

## 数据流和接口

```mermaid
flowchart TD
    A["PQR 与 APBS 输入"] --> C["原子数组、网格和物理参数"]
    B["JAX 数组与 OpenMM 适配"] --> C
    C --> D["电荷映射、介电场、离子场和边界"]
    M["外部网格场"] --> E["离散 PB 问题"]
    D --> E
    E --> F["单态 PB 求解"]
    F --> G["电势场、原子势和收敛诊断"]
    G --> H["OpenDX 与 APBS 能量输出"]
    G --> I["参考态差分与现有 MM/PBSA"]
```

- **主机端准备。** 读文件、规范化单位、校验参数、确定网格和静态工作区尺寸。物理参数包括温度、介电常数、离子模型和半径。求解配置包括精度、残差容差、迭代预算和预条件器。更换求解策略时使用同一组已构造的物理场。
- **设备端原子和网格。** 复用 `coords[N,3]`、`q[N]`、`radii[N]` 的独立数组。电势、源项和离子系数存于 `[nx,ny,nz]` 节点，三个介电数组分别存于相邻节点之间的 x、y、z 面。静态网格保存原点、形状和间距。第一阶段沿用等间距的长方体网格，后续逐轴间距须同步贯穿 stencil、体积因子、边界与多重网格。诊断可用全 FP64，生产基线沿用 FP32 网格与 FP64 归约。
- **单态求解。** 接收离散场、Dirichlet 边界和可选的内部初值，返回所需的电势、残差、迭代次数和收敛状态。场组装也可从离散图直接输入。边界与初值独立传递，暖启动只复用内部电势。能量、原子势和 DX 写出由请求决定，输出所需的整张场才从设备侧取回。
- **批处理。** 先接通现有固定网格轨迹路径，保持 C/R/L 共用网格与相位。多分子按网格、数据类型和原子容量分组，再按显存选择分块批量或顺序求解。显式区分 padding 与物理原子，零电荷原子仍可参与介电表面的构造。记录编译次数和组内峰值显存，再决定批大小。

## 数学和求解策略

令 $u=e\phi/(k_BT)$。对内点，复用当前的守恒通量离散：

$$
R_i(u)=
\sum_{j\sim i} \epsilon_{ij}\frac{u_i-u_j}{h^2}
+\bar\kappa_i^2 f(u_i) - 4\pi\ell_{B,\mathrm{vac}}\rho_i = 0.
$$

在线性 PB 中 $f(u)=u$。对称 1:1 电解质的非线性模型使用 $f(u)=\sinh u$，现有 JAX 求解器在高势时使用续接函数。做非线性 APBS 兼容验收时须明确这条续接是否被触发，并分别对拍残差方程、势场和离子能量。对其他离子组成，先根据输入及所选方程判定能否等价表示。

Dirichlet 壳层固定，线性求解可将边界贡献移到内点右端。PCG 的对称性与正定条件在内点算子和预条件器上检查。现有高介电反差路径以多重网格 V-cycle 预条件 PCG 为基准。多重网格的粗层用于求解同一离散问题。APBS focusing 则先解大盒子，再把粗势插值成小盒子的边界，形成一系列独立网格问题。两者分别实现和验收。[APBS focusing 说明](https://apbs.readthedocs.io/en/latest/using/input/old/elec/mg-auto.html)

溶剂化能先沿用现有离散定义。线性电荷贡献用同一组权重将溶剂势和参考势插回原子并取差，再计算 $\tfrac12\sum_i q_i(u_{\mathrm{solv},i}-u_{\mathrm{ref},i})$，乘以摩尔热能 $RT$。非线性离子项及现有自项修正分量分别可见。APBS 输入的单态能量和显式多态能量差保留各自的语义。首轮兼容基线固定 298.15 K，任意温度需同时核准源项、边界、屏蔽项、势输出单位及能量换算，因为当前源项和能量使用 298.15 K 常量。[单位常量](../jaxpbsa/constants.py) · [能量实现](../jaxpbsa/pb/energy.py)

## APBS 兼容范围

[APBS 功能清单与验收](JAXPBSA_2_0_APBS_FEATURES.md) 给出按命令、数据、模型和输出拆分的完整设计附录，包含规则网格之外的 APBS 功能与源码中的版本差异。

首个端到端算例采用旧格式 `READ mol pqr`、单个 `ELEC mg-manual`、显式等间距网格、`lpbe`、`chgm spl0` 和 `bcfl zero`。零边界用于数值对拍。起步先固定一组无盐离散图和电势输出，再接通由 PQR 自行生成介电场的输入路径。首个输出是 `write pot dx`，随后验证原子势和单态能量。DX 按 x、y、z 节点顺序，z 最快，面场同时核对半格偏移。输入检查报告未实现的选项和组合，网格核对采用运行实际生成的尺寸、原点和间距，APBS 在 `dime` 与 `nlev` 不匹配时可能调整尺寸。[mg-manual](https://apbs.readthedocs.io/en/latest/using/input/old/elec/mg-manual.html) · [dime](https://apbs.readthedocs.io/en/latest/using/input/old/elec/dime.html) · [OpenDX](https://apbs.readthedocs.io/en/latest/formats/opendx.html)

两个必须逐项核对的例子有直接工程影响。

- **介电与离子图。** 当前 binary 路径以形态学构造 SES，将节点介电系数调和到面，离子排除按现有 SES 膨胀构造。APBS `srfm mol` 的离子可及性文档定义是膨胀的 van der Waals 原子体，两个实现需要按方程实际使用的面和离子系数对拍。外部图通道用于先隔离 stencil 差异，随后再检验分子到图的实现。[当前介电图实现](../jaxpbsa/pb/surface.py) · [APBS srfm](https://apbs.readthedocs.io/en/latest/using/input/old/elec/srfm.html) · [APBS usemap](https://apbs.readthedocs.io/en/latest/using/input/old/elec/usemap.html)
- **远场边界。** 当前 `dh_boundary_values` 以单中心净电荷构造 Debye–Hückel 边界。APBS 文档将 `sdh` 定义为包含偶极与四极矩的单球边界。用净电荷为零、偶极非零的构型检查两者，核实参考版本实际行为后再支持对应关键字。[当前边界实现](../jaxpbsa/pb/operator.py) · [APBS bcfl](https://apbs.readthedocs.io/en/latest/using/input/old/elec/bcfl.html)

第二阶段按可用性补盐、APBS 分子表面和远场边界、溶剂/均匀参考两态与能量表达式，再扩到 focusing、`mg-auto`、更高阶电荷映射、`npbe` 及其他输入格式。覆盖表按具体命令和组合更新。第一版产品范围是规则网格有限差分。有限元、边界元和其他 APBS 求解家族单独评估。[APBS chgm](https://apbs.readthedocs.io/en/latest/using/input/old/elec/chgm.html) · [APBS 输出字段](https://apbs.readthedocs.io/en/latest/using/input/old/elec/write.html)

源码参考固定为 [APBS 上游快照 1fcfba717d00e](https://github.com/Electrostatics/apbs/tree/1fcfba717d00ec2af6691d27b1ba4168ae60c9b0)。历史 [JAXPBSA 设计](../DESIGN.md) 使用 APBS 3.4.1 进行交叉验证。数值基线另行记录实际可执行文件的版本、配置和生成输入，使文档、源码快照与可执行参考的差异可追溯。

## CUDA 与新求解算法

先在现有 JAX 路径上扩展 [分阶段 profiler](../scripts/profile_stages.py)，覆盖场组装、外边界、参考边界、PDE、能量归约与完整调用。根据不同网格、分子和精度实测挑第一项。面通量 stencil 与向量更新、V-cycle 数据搬运、表面栅格化及分块库仑边界都是候选。评估 stencil 时检查 XLA 实际融合与中间张量，评估边界时同时测溶剂态和参考态的占比。

CUDA 优先作为 JAX FFI 调用的小范围内核接入。沿用 JAX 的设备数组和 XLA 提供的 stream，固定算子形状、布局、精度、归约语义及临时缓冲需求。CPU 和纯 JAX GPU 继续提供可运行的参考路径。内核先做原语级对拍，再在相同方程、精度、终止条件和输出上比较完整用时、收敛和峰值显存。记录编译、首帧、设备驻留稳态与含输入输出的时间。只在前后端数学与端到端结果成立后选择默认执行路径。[JAX FFI](https://docs.jax.dev/en/latest/ffi.html)

FFT/DST 预条件、Chebyshev smoother 和界面感知多重网格可在固定离散场上替换现有预条件器。域分解、块 Krylov 和学习型预条件后续也走同一求解输入。候选算法对拍真实残差、电势与能量，再比较求解时间、显存和不同介电反差下的失败率。

## 导数与原子力

对收敛的离散问题做隐式微分。设 $F(u,\theta)=0$，用 $F_u^T\lambda=\partial E/\partial u$ 求伴随场，再组合显式能量导数与 $-\lambda^T F_\theta$。边界随坐标变化时，其贡献进入 $F_\theta$。首轮验证固定网格和介电场上的电荷或源项导数，之后加入坐标、插值、光滑介电场及参考态贡献。二值体素表面存在跨格跳变，坐标力承诺以采用的连续模型和有限差分验证范围为准。CUDA 路径与 JAX 路径共享同一导数定义，外部算子的批处理和反向规则按需实现。[JAX 隐式线性求解](https://docs.jax.dev/en/latest/_autosummary/jax.lax.custom_linear_solve.html) · [JAX FFI 微分](https://docs.jax.dev/en/latest/ffi.html)

## 实施顺序与验收

| 阶段 | 施工内容 | 完成条件 |
| --- | --- | --- |
| 1. 单态 PB | 提取场组装、单态求解与观测量计算的边界，接回 `make_frame_solver` 和现有调用。建立给定离散图的入口。 | 单态求解可单独运行。已有 [PB 回归](../tests/test_pb.py) 与现有 MM/PBSA 路径通过。用制造解检查内点边界处理，并按参考态条件检查 DST 与 PCG。 |
| 2. APBS 对拍 | 接通 PQR 与最小 `mg-manual`，输出 DX。先比较固定离散图，再比较各自从同一 PQR 构图的完整路径。 | 单离子、有偶极的双原子、一个小分子依次跑通。保存输入、网格、单位、参考版本、残差、势误差和能量误差。分清离散、边界、输出与迭代误差。 |
| 3. 兼容扩展和性能 | 扩大可用关键字集、接回批处理。完整 profile 后选择第一项原生 CUDA 算子。 | 已支持的组合可复现。对相同精度、残差容差、输出和硬件条件，记录纯 JAX 与启用 CUDA 的端到端差异。 |
| 4. 导数和可替换算法 | 加入伴随与连续模型验证。用同一冻结离散问题评估新预条件器或求解策略。 | 伴随与中心差分在规定范围内一致。新算法达到相同解误差并有可复现的用时或稳健性收益。 |

对拍先查源项总电荷、格点和面坐标，再查边界壳层与内点真实残差，最后对齐全场、原子势和能量。近零量用绝对误差，其余同时记录绝对和相对误差。物理误差额外做网格间距和亚格点相位敏感性。数值阈值依据精度、参考输出精度和离散误差在基线试跑后冻结。

第一批实现的交付物是一个可从 PQR 求出电势并写 DX 的独立 JAX 入口，一个固定同网格、同边界、同离散场的 APBS 对拍算例，以及覆盖原有 `make_frame_solver` 能量和轨迹入口的回归结果。
