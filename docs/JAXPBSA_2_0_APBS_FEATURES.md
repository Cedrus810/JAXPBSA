# JAXPBSA 2.0 的 APBS 功能清单与验收

2026-12-01 · 设计附录

这份清单把 APBS 的使用能力拆到命令、离散模型、输出字段和计算工作流。**APBS 兼容是输入、数学模型与输出的组合属性。** 例如 `mg-auto`、`npbe`、`srfm spl2` 和 `calcforce comps` 必须按组合验收。开发优先级沿用 [2.0 整体设计](JAXPBSA_2_0_DESIGN.md)。

参考是本地 APBS 上游快照 `1fcfba717d00e`，其 `VERSION` 为 `3_5_0`，以及公开 3.4.1 文档。以下区分文档给出的行为、快照里的解析与执行路径，以及尚待可执行文件对拍的组合。APBS 可选模块受构建开关影响。冻结用例时同时记录实际参考二进制的版本、构建配置和输入方言。[上游源码](https://github.com/Electrostatics/apbs/tree/1fcfba717d00ec2af6691d27b1ba4168ae60c9b0) · [APBS 文档](https://apbs.readthedocs.io/en/latest/using/) · [构建选项](https://github.com/Electrostatics/apbs/blob/1fcfba717d00ec2af6691d27b1ba4168ae60c9b0/CMakeLists.txt)

## 1. 入口、分子和外部场

| APBS 功能 | JAXPBSA 2.0 的拆分和验收 |
| --- | --- |
| 命令行输入文件、`--help`、`--version`、`--config` | 先提供独立运行入口和 Python API。记录解析后的物理、网格、精度、求解配置和实际后端。APBS CLI 兼容开关按使用需求接入。 |
| CLI 文本结果、`--output-file` 与 `--output-format=flat` | 结构化结果作为内部输出。需要替换 APBS CLI 的工作流再验收 stdout、flat 输出和退出状态。快照的 CLI 明确拒绝旧 XML 输出选项。 |
| 旧格式 `READ`、`ELEC`、`APOLAR`、`PRINT`、`END`、`QUIT` | 首批支持最小 `READ/ELEC/WRITE`。后续加入注释、引用路径、重复块、命名、数字 ID 与跨块引用。对无效选项、重复声明和不支持的组合保留块名及行号。 |
| `READ mol pqr` | 首批读取原子坐标 Å、电荷 e、半径 Å，保留原子顺序和可用的标识。覆盖有无链 ID、零电荷原子、负坐标与坏记录。用 JAX 数组直接调用时走同样的输入检查。 |
| `READ mol pdb`、`READ parm flat/xml`、源码里的 `READ mol xml` | 使用 APBS 参数表补电荷、半径及可用的 LJ 参数。复用现有分子数组，另做参数匹配和缺项检查。XML 结构、XML 参数和 CLI XML 输出是三个不同接口。 |
| `READ charge` / `usemap charge` | 导入节点固定电荷密度 e/Å³，替代分子电荷映射。核对格点、电荷积分和单位。与仍需分子数据的边界或能量组合单独验收。 |
| `READ diel` / `usemap diel` | 导入 x、y、z 三个半格偏移面。APBS 外部面图与当前 JAX 内部面数组的尺寸约定不同。按物理坐标配准并明确外边缘面取舍，逐面检查 stencil 读到的系数。 |
| `READ kappa` / `usemap kappa` | 导入 APBS 离子图。通过读写往返和非零盐样例厘清无量纲可及度、屏蔽量和方程系数；仍应用离子参数。 |
| `READ pot` / `usemap pot` | 读前一次电势图，供 `bcfl map` 生成边界。验证单位、网格域覆盖和插值。 |
| 网格输入 `dx`、`gz`、`dxbin` | 先支持 ASCII DX，后续增加 gzip 和源码识别的二进制 DX。对长方网格、三轴步长、序列化顺序、大小端和错误文件给出明确结果。 |
| `READ mesh mcsf`、`usemesh` | FE 网格输入，归自适应有限元工作流。 |
| YAML/JSON `read/calculate/process` | 在同一规范化任务上实现输入适配。公开文档有 FD、FE、BEM 和 nonpolar schema。快照 C CLI 进入 `NOsh_parseInput`，Python `Calculate` 聚合类只接受 `nonpolar`。对实际参考工具逐个确认 schema 能否执行。 |

[APBS READ](https://apbs.readthedocs.io/en/latest/using/input/old/read.html) · [APBS usemap](https://apbs.readthedocs.io/en/latest/using/input/old/elec/usemap.html) · [YAML/JSON 输入](https://apbs.readthedocs.io/en/latest/using/input/new/index.html) · [C 入口](https://github.com/Electrostatics/apbs/blob/1fcfba717d00ec2af6691d27b1ba4168ae60c9b0/src/main.c) · [C 解析器](https://github.com/Electrostatics/apbs/blob/1fcfba717d00ec2af6691d27b1ba4168ae60c9b0/src/generic/nosh.c) · [Python Calculate](https://github.com/Electrostatics/apbs/blob/1fcfba717d00ec2af6691d27b1ba4168ae60c9b0/apbs/input_file/calculate/__init__.py)

## 2. 规则网格、方程与求解

| APBS 功能 | JAXPBSA 现状与建设项 |
| --- | --- |
| `mg-manual`、`dime` | 单个显式离散问题。已有规则网格、matrix-free stencil 和单帧求解器内部实现。补独立单态入口，记录请求和实际节点数。 |
| `grid`、`glen`、`gcent` | 统一步长或物理长度与网格中心。支持直接坐标及分子编号居中。先支持等间距长方网格，后续三轴步长同时进入面通量、沉积体积、插值、DX、DST 和多重网格。 |
| `nlev`、`etol` | 核对 APBS 的网格可用层数与尺寸调整。快照解析 `nlev` 时给弃用提示。记录原始 APBS 容差语义和 JAX 的实测内点残差，按相同解误差进行比较。 |
| `mg-auto`、`cglen/cgcent`、`fglen/fgcent` | 大盒粗势作为小盒细网格的 Dirichlet 边界。新增自动构造粗细网格、跨格插值和多阶段运行。JAX 的 V-cycle 继续用于一个离散问题内部。 |
| `mg-para`、`pdime`、`ofrac`、`async` | 并行 focusing 的子域拆分、重叠、分区编号、局部地图、能量与力汇总。先验收串行分区行为，再评估多设备。源码文档还描述了无 MPI 时顺序运行全部分区的模式。 |
| `mg-dummy` | 只生成电荷、介电、离子可及性及其他几何场。把现有构图函数接到独立入口，验证不调用求解器且生成图与实际求解所用图一致。 |
| `lpbe` | 已有变系数七点 stencil 和 Jacobi/MG 预条件 PCG。对拍同一离散算子的内点、边界、真实残差和电势。 |
| `npbe` | 已有 1:1 `sinh` 模型、高势延拓和阻尼 Newton。补 APBS 多种离子的 Boltzmann 项、实际能量定义和兼容验证。用零盐、弱势、强势、多盐种以及非收敛案例覆盖。 |
| `lrpbe`、`nrpbe` | 正则化点电荷，求反应势并按需恢复总势。快照的 MG 初始化拒绝两者。FE 源码包含相应分支，同时 `nrpbe` 在通用参数报告处有显式断言。FE 支持须按可执行版本确认。 |
| `smpbe` | 解析器和方程历史实现留有尺寸修正 PB，快照的 MG 初始化明确禁用。列入上游识别与诊断，用例不计成功求解。 |
| `pdie`、`sdie`、`temp` | 已有内外介电数值及部分温度支持。第一批固定 298.15 K，温度扩展同时贯通源项、Debye 长度、边界、势与能量。 |
| 重复 `ion charge/conc/radius` | 保存每种离子的价数、浓度和排除半径，验证体相电中性。APBS 常规离子可及规则使用最大的离子半径。线性离子强度与非线性物种求和分别测试。 |
| APBS PMG 求解路径、CPU OpenMP | 作为外部参考条件记录。JAX 维持现有 PCG、DST 和 V-cycle，并报告端到端误差、时间和显存。快照解析历史 `useaqua`，运行路径明确禁用 Aqua。MG 块里的旧 `gamma` 只消费参数并输出弃用提示。 |

[APBS ELEC](https://apbs.readthedocs.io/en/latest/using/input/old/elec/index.html) · [mg-manual](https://apbs.readthedocs.io/en/latest/using/input/old/elec/mg-manual.html) · [mg-auto](https://apbs.readthedocs.io/en/latest/using/input/old/elec/mg-auto.html) · [mg-para](https://apbs.readthedocs.io/en/latest/using/input/old/elec/mg-para.html) · [ion](https://apbs.readthedocs.io/en/latest/using/input/old/elec/ion.html) · [MG 初始化](https://github.com/Electrostatics/apbs/blob/1fcfba717d00ec2af6691d27b1ba4168ae60c9b0/src/routines.c#L1418)

## 3. 电荷、表面、边界与膜

| APBS 功能 | JAXPBSA 现状与建设项 |
| --- | --- |
| `chgm spl0` | 已有三线性 8 点 scatter 和配对插值。对拍非格点位置、格点边缘、零电荷以及平移半格的电荷分布。 |
| `chgm spl2`、`chgm spl4` | 按快照的 `bspline2/bspline4` 分段权重实现。公开页称 cubic/quintic，快照函数为分段二次/四次，每轴最多 3/5 个非零权重，三维最多 27/125 点。验收总电荷、近边界行为和权重导数。APBS 的 `atompot` 另按该输出自身的插值规则验收。 |
| `srfm mol` | 新增 APBS 面介电和离子图模型。核对非零探针的分子表面、零探针的 van der Waals 表面，以及膨胀原子球定义的离子排除。现有 voxel SES 路径继续提供 JAXPBSA 原生模型。 |
| `srfm smol` | 单独实现并对拍 APBS 的九点调和平均对介电场和离子场的影响。 |
| `srfm spl2`、`srfm spl4`、`swin` | 分别验证三次与七次表面过渡、过渡宽度、介电及离子系数和力。源码另含 `srfm spl3` 五次分支，按参考二进制的用例确认。 |
| `srad`、`sdens` | 分开处理探针和表面采样密度，按具体表面或后端判定生效规则。用双球接触与空腔测模型差异，报告面场误差及网格相位敏感性。 |
| `bcfl zero` | 第一批实现零 Dirichlet 壳层。用制造解检验，作为比较共同离散场的基线。 |
| `bcfl sdh` | APBS 快照执行路径计算单极、偶极、无迹四极。当前 JAX 只用净电荷。补矩、球心/半径、介电常数与温度语义，用单点、零净电荷非零偶极和四极用例对拍六面边界。 |
| `bcfl mdh` | 逐原子半径与电荷的屏蔽势求和。可复用 JAX 参考态库仑边界的分块组织，再校准有盐公式和零盐极限。 |
| `bcfl focus` | 仿射场上验证插值精度及 coarse-to-fine 坐标。检查超出前级网格时 APBS 的边界补值行为，再做真实分子接力。 |
| `bcfl map` | 读已保存电势图并取目标壳层，验证跨网格插值、外域和重启动。 |
| `bcfl mem`、`zmem/Lmem/mdie/memv` | 源码解析并执行膜边界。单列膜位置、厚度、介电与膜电势以及对应场构造。需要平面膜测试和固定参考输入。 |

[电荷分配](https://apbs.readthedocs.io/en/latest/using/input/old/elec/chgm.html) · [分子表面](https://apbs.readthedocs.io/en/latest/using/input/old/elec/srfm.html) · [边界](https://apbs.readthedocs.io/en/latest/using/input/old/elec/bcfl.html) · [上游 stencil、输出与边界](https://github.com/Electrostatics/apbs/blob/1fcfba717d00ec2af6691d27b1ba4168ae60c9b0/src/mg/vpmg.c) · [JAX 电荷](../jaxpbsa/pb/charges.py) · [JAX 表面](../jaxpbsa/pb/surface.py)

## 4. 场、能量和力的输出

| APBS 结果 | 实现与对拍 |
| --- | --- |
| `write pot` | 节点总电势，单位为该计算温度的 $k_BT/e$。独立请求只返回一态。验证 DX 中网格坐标、轴序、势单位与全场误差。 |
| `write atompot` | 按原子输入顺序输出总势。MG 源码经 `Vgrid_value` 取样，单独测试靠近格点和亚格点位置。 |
| `write charge` | 固定电荷密度，验收总电荷与逐点值。 |
| `write dielx/diely/dielz` | 各面介电系数，核对三套半格原点、尺寸和边缘层。 |
| `write kappa` | 快照 C 解析和输出路径存在。与 APBS 导入同一文件的结果及实际方程系数对拍。 |
| `write smol`、`sspl` | 分子和 spline 两种溶剂可及图，按各自定义重建，测试域内外和界面过渡。 |
| `write vdw`、`ivdw` | 原始原子有效体积与膨胀后离子可及图，核查零探针、离子半径及补集方向。 |
| `write lap`、`edens` | 分别输出势的 Laplacian 与 $-\nabla\cdot\epsilon\nabla\phi$。用恒定介电和解析离散场核对符号及边界值；离子项另外记录。**2026-12-04 按快照源码核实**（`vpmg.c:1060-1108`）：`lap` 实为 (u_xx+u_yy+u_zz)/3（`Vgrid_curvature` cflag=1），壳层为 0；`edens` 实为 ε·\|∇u\|²（ε 由 `Vacc_molAcc` 给出），不是 −∇·ε∇φ。实现以源码为准，已与 3.4.1 对拍。 |
| `write ndens`、`qdens` | 离子数密度和电荷密度，分别对拍体相值、价数权重、离子排除域和高势下的表达式。 |
| `write 3dmap` | 在通用 C 解析器设置 PB-AM 的输出标志，归到 PB-AM/PB-SAM 选项。 |
| 输出格式 `dx/gz/dxbin/uhbd/avs/flat` | ASCII DX 优先。其余按具体计算类型与字段组合支持。FE 的 AVS UCD 属于非结构网格，原子势 flat 属于按原子记录。 |
| `writemat poisson/full` | 文档描述 Harwell–Boeing 的 Poisson 算子输出。快照解析器也接受完整 PB 线性化的 `full`，但 MG 写矩阵函数把实际写出调用注释掉了。若有使用需求，先确认参考版本，再在诊断路径生成并对拍矩阵乘积。JAX 求解继续使用 matrix-free stencil。 |
| `calcenergy no/total/comps` | 支持请求关闭、单态总能与能量分量。先固定参考单位和输出项，再验证每原子及体积分量的表意。JAX 已有反应场能和现有非线性离子项，单态 APBS 能量需独立对拍。 |
| 极性溶剂化能 | 在同一网格上比较溶剂与均匀参考态，明确盐、介电、边界及输出差值。沿用已有 DST 参考解的适用条件。单离子同时比 Born 极限与有限网格参考。 |
| `calcforce no/total/comps` | APBS 有分子总力、原子总力及 `qf/db/ib` 三个分量。JAX 需给出力的数学定义和适用表面/方程，用有限差分和 APBS 同时验收。分量对拍完成后才提供相应兼容输出。 |
| `PRINT elecEnergy/elecForce/apolEnergy/apolForce` | 实现按对应结果类型的名称或编号做加减，检查单位和力数组的原子对应。快照也识别旧 `energy/force` 写法，纳入旧输入测试。 |
| YAML/JSON `process` | schema 描述 `sums/products/exps`，与旧 `PRINT` 的加减分别实现。若支持网格算术，先验收维度、单位与网格配准。 |

[场输出](https://apbs.readthedocs.io/en/latest/using/input/old/elec/write.html) · [OpenDX](https://apbs.readthedocs.io/en/latest/formats/opendx.html) · [PRINT](https://apbs.readthedocs.io/en/latest/using/input/old/print.html) · [C 输出参数](https://github.com/Electrostatics/apbs/blob/1fcfba717d00ec2af6691d27b1ba4168ae60c9b0/src/generic/pbeparm.c) · [C 输出与能量流程](https://github.com/Electrostatics/apbs/blob/1fcfba717d00ec2af6691d27b1ba4168ae60c9b0/src/routines.c)

## 5. 非极性溶剂化

| APBS 功能 | 现有基础和验收 |
| --- | --- |
| `APOLAR`、`mol`、`srfm sacc`、`srad`、`sdens` | 单独的非极性计算，复用分子与半径输入。现有 JAX Shrake–Rupley SASA 可作为面积计算候选，先对拍 APBS 的采样/可及性定义。 |
| 表面张力 `gamma` 乘面积 | 从单球与双球面积起测，核对探针、系数单位和逐原子贡献。 |
| 压力 `press` 乘体积 | 需要独立的可及体积求积和体积力，先用球体与交叠双球验证。 |
| 吸引色散积分，`bconc`、参数表、`grid`、`swin` | 接入 APBS 所需 LJ 参数、溶剂密度、离散和可及域。旧 APOLAR `dime/glen` 已由 `grid` 取代。先用单原子与烷烃分别对拍面积、体积和 APOLAR 溶质–溶剂色散。 |
| `calcenergy`、`calcforce`、`dpos`、`temp` | 非极性总能、分量与力，核实有限差分步长、温度和各项归约。接入统一结果组合接口。 |

[APBS APOLAR](https://apbs.readthedocs.io/en/latest/using/input/old/apolar/index.html) · [JAX SASA](../jaxpbsa/sa/jax_sr.py)

## 6. 其他求解家族和构建支持

这些功能纳入 APBS 全景。规则网格主线共用原子输入、单位与结果接口。是否实现独立数值核心，由对应使用场景与验收用例决定。

| APBS 家族 | 功能边界与实现拆分 |
| --- | --- |
| `fe-manual` / FEtk | 四面体等非结构网格上的自适应有限元，含网格导入、预细化、误差估计、自适应加密、`maxvert/maxsolve`、正规化 PB 与非结构场输出。快照 CMake 直接引入 FEtk。 |
| `tabi`、`bem`、`bem-manual` / TABI-PB | 分子界面三角网格、线性 PB 边界积分、树码与迭代求解。应分别验收表面网格生成器、树码参数、原子势和能量。构建项 `ENABLE_BEM`。 |
| `pygbe` | 快照解析并在可选构建中调用外部边界元后端。作为外部运行器接口记录。构建项 `ENABLE_PYGBE`。 |
| `geoflow`、旧文档 `geoflow-auto` | 极性/非极性自由能耦合，电势与界面一起求解。独立处理压力、表面张力、色散与收敛。快照 C 入口接受 `geoflow`，拒绝 `geoflow-manual/none`。构建项 `ENABLE_GEOFLOW`。 |
| `pbam`、旧文档 `pbam-auto` | 球形对象的解析多极表示。文档包含电势、能量、力、力矩和布朗动力学。静态解和动力学按版本及构建分开核对。构建项 `ENABLE_PBAM`。 |
| `pbsam`、旧文档 `pbsam-auto` | 重叠球覆盖、部分暴露表面积分与半解析多极求解，含相应电势、能量、力、力矩与布朗动力学接口。构建项 `ENABLE_PBSAM`。 |
| Python 绑定、静态/共享库、MPI、OpenMP、iAPBS | 属于调用或部署能力。JAX Python API 是首要接口。原生 CUDA 通过 JAX FFI，后续按调用场景评估共享库、分布式和外部仿真接口。 |

[APBS 求解器目录](https://apbs.readthedocs.io/en/latest/using/input/old/elec/index.html) · [可选构建](https://github.com/Electrostatics/apbs/blob/1fcfba717d00ec2af6691d27b1ba4168ae60c9b0/CMakeLists.txt) · [快照命令分派](https://github.com/Electrostatics/apbs/blob/1fcfba717d00ec2af6691d27b1ba4168ae60c9b0/src/generic/nosh.c#L1224)

后续需要对接这些家族时，按各自参数和输出建用例。

| 家族 | 参数和输出的验收单位 |
| --- | --- |
| FEtk | 域长度 `domainLength`，网格输入 `usemesh`，预加密 `akeyPRE/targetNum/targetRes`，误差估计 `ekey`，求解加密 `akeySOLVE` 与预算 `etol/maxsolve/maxvert`。分别检查解误差、节点数和能量。 |
| TABI-PB | `mesh` 生成和 `sdens/srad`，树码 `tree_order/tree_n0/mac`，`outdata` 与原子势。至少比较一个固定三角网格和一个重新生成的网格。 |
| Geoflow | `gamma`、`press`、`vdwdisp`、`etol` 与极性参数。分开记录界面、极性/非极性分量及收敛；盐支持按对应实现实测。 |
| PB-AM / PB-SAM | `runtype`、`runname` 与输出网格 `3dmap/grid2d/dx`，物理参数 `salt/temp/units`，动力学输入 `xyz/pbc/randorient/ntraj/diff/term/termcombine`。PB-SAM 另有球面离散与积分数据 `surf/mesh/usemesh/imat/exp/tolsp`。各选项按实际构建及输入方言确认。 |

[FEtk 输入](https://apbs.readthedocs.io/en/latest/using/input/old/elec/fe-manual.html) · [TABI-PB 输入](https://apbs.readthedocs.io/en/latest/using/input/old/elec/tabi.html) · [Geoflow 输入](https://apbs.readthedocs.io/en/latest/using/input/old/elec/geoflow-auto.html) · [PB-AM 输入](https://apbs.readthedocs.io/en/latest/using/input/old/elec/pbam-auto.html) · [PB-SAM 输入](https://apbs.readthedocs.io/en/latest/using/input/old/elec/pbsam-auto.html)

## 7. 工具与使用工作流

| 功能组 | 对应实现或交付 |
| --- | --- |
| 网格大小建议和输入生成 | `psize.py`、`inputgen.py`、`mgmesh`。现有 `make_grid` 可以复用作 JAX 自有入口，APBS 兼容另验收网格中心、padding 和尺寸调整。 |
| 标量场点采样、比较、算术 | `value/multivalue`、`similarity`、`analysis`、`dxmath`。共用 OpenDX I/O、张量采样和网格坐标，验证插值和网格配准。 |
| 网格合并、重采样、裁剪、平滑 | `mergedx/mergedx2`、`smooth`。可用于 focusing、分区输出及可视化复现。验证重叠处理、输出原点与间距。 |
| 格式转换和命名转换 | `del2dx`、`dx2mol`、`dx2uhbd`、`uhbd_asc2bin`、`qcd2pqr.awk`、`amber2charmm.sh`、`WHATIF2AMBER.sed`，以及源码里的各向同性 Plotkin 格式 `tensor2dx`。按实际数据流采用工具或适配器。 |
| 小分子静电参考和 I/O benchmark | `born`、`coulomb`、`benchmark`。与现有 Born 回归、库仑参考和分阶段 profiler 衔接。 |
| 溶剂化、结合、盐效应、可视化 | 溶剂/参考差、复合物/组分差、盐浓度扫描、DX 给 PyMOL 或 UnityMol。上游另有 ionization、pKa、PMF 示例作为编排参考。 |
| PDB2PQR/PROPKA、Web 服务及包装 | 保留从 PQR 或参数化数组进入的边界。分子准备、质子化和服务部署各自在其已有工具中完成。 |

[APBS 工具](https://apbs.readthedocs.io/en/latest/using/tools.html) · [网格工具源码](https://github.com/Electrostatics/apbs/tree/1fcfba717d00ec2af6691d27b1ba4168ae60c9b0/tools/mesh) · [使用示例](https://apbs.readthedocs.io/en/latest/using/) · [上游回归清单](https://github.com/Electrostatics/apbs/blob/1fcfba717d00ec2af6691d27b1ba4168ae60c9b0/tests/test_cases.cfg)

## 8. 施工与验收顺序

| 批次 | 功能组合 | 判定 |
| --- | --- | --- |
| 1. 可运行的独立 PB | `PQR + mg-manual + lpbe + spl0 + bcfl zero + write pot dx`，无盐、298.15 K，先允许注入面图和电荷图。 | 制造解、Born 单离子和零净电荷偶极。先对拍固定场上的 stencil、边界、解与 DX，再接通从 PQR 自主构图。保留现有 MM/PBSA 回归。 |
| 2. 常用 APBS 工作流 | `mg-dummy`、`srfm mol/smol`、盐、`sdh/mdh/map/focus`、`mg-auto`、`spl2/spl4`、`atompot`、单态能和 `PRINT elecEnergy`。 | 同分子独立构图、粗细域接力、溶剂化能和复合物差值。先用上游小算例，再用 S4 或现有 JAXPBSA 固定帧。 |
| 3. 物理模型和可观测量 | 三轴间距、一般离子组成、`npbe`、派生场、分量能、力与 APOLAR 按实际用例补齐。 | 几何与物理场导入导出往返。用零盐与弱场极限、强势、混合盐、中心差分、膜或非极性专用案例分别验收。 |
| 4. 性能与其余兼容 | 并行 focusing、补充格式与工具、YAML/JSON 适配，评估其他求解家族。CUDA 在每个已冻结的算例上按 profiling 选热点。 | 对各组合记录已解析、已执行、已对拍和性能实测四类证据。CUDA 比较固定模型、网格、精度、残差与输出。 |

每个兼容用例归档输入和参考版本，顺序核查 **规范化参数 → 网格 → 电荷与系数图 → Dirichlet 壳层 → 内点残差与势 → 能量或力 → 输出序列化**。有差值时以第一个出现差值的量定位。全场误差同时报告整体 RMS、最大误差、近界面误差和原子势误差。性能比较在正确性通过的用例上记录设备驻留稳态、含 I/O 的耗时、峰值显存及迭代数。

建议先从上游已有的 Born、atom potentials、`vgrid_dx`、`vpmg_fill`、`npbe_boltzmann`、`mg_para`、`vacc_surf` 和中间能量检查取参考。用例和数值容差在正式对拍后冻结。[APBS 测试注册](https://github.com/Electrostatics/apbs/blob/1fcfba717d00ec2af6691d27b1ba4168ae60c9b0/tests/CMakeLists.txt) · [JAXPBSA PB 回归](../tests/test_pb.py)
