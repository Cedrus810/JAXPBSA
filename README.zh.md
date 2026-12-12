# JAXPBSA

[**English →**](README.md)

用 JAX 做静电学计算,CPU 或 GPU 上运行。包版本 **1.3.0**。三层共用同一个 PB 核心,逐层向上:

| 层 | 包 | 用途 | 单位 |
|---|---|---|---|
| **可微引擎**(3.0) | `jaxpbsa.engine` | 穿过 PB 解求能量、力、HVP 和模型参数梯度 | nm、e、kJ/mol |
| **APBS 兼容 PB 核心**(2.0) | `jaxpbsa.pb`、`jaxpbsa.apbs` | 单态 Poisson / LPB / NPB 求解与力,对拍 APBS 3.4.1 | Å、e、kT 或 kcal/mol |
| **MM/PBSA**(1.0) | `jaxpbsa.online`、`jaxpbsa.mm`、`jaxpbsa.sa` | OpenMM 轨迹的离线与在线 ΔG_MM/PBSA | Å、kcal/mol |

3.0 没有改 2.0 和 1.0 的 API 与默认值;三层的单位和能量定义不同,数字不能互换(见[层间迁移](#层间迁移))。

**状态:研究代码。** 每个实测数字都记在 [`RESULTS.md`](./RESULTS.md),并注明测量的机器。

## 1. 可微引擎(`jaxpbsa.engine`)

```python
import jax
import numpy as np
from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.pb.single_state import SolveConfig

system = System.create(positions=np.array([[-0.2, 0.0, 0.0], [0.2, 0.0, 0.0]]),   # nm
                       charges=[1.0, -0.6], radii=[0.18, 0.16])                   # e, nm
grid = Grid(origin_nm=(-0.8, -0.8, -0.8), shape=(33, 33, 33), spacing_nm=0.05)
model = pb_model(eps_in=2.0, eps_out=78.54, salt_molar=0.15, boundary="sdh")       # 线性 PB
# 非线性:pb_model(2.0, ions=((1, 0.15), (-1, 0.15)), boundary="zero")
engine = Engine(model, grid, max_radius_nm=0.18, solver=SolveConfig(tol=1e-8, max_iter=20000))

out = engine.energy_and_forces(system)    # 能量、力、dE/dq、dE/dradii、grad_valid、状态码
hv = engine.hvp(system, np.ones((2, 3)))  # Hessian–向量积;可带前导批维
e = engine.energy(system)                 # 同一能量,可直接 jax.grad
```

- **能量**是两态反应场能 `U = ΔJ* − ΔW_out`(溶剂态减参考态,计入边界模型的盒外场能)。
- **力**用包络定理,每次 2 次求解。`jax.grad(engine.energy)` 走隐式解,两者一致到 1e-11。
- **模型参数梯度**(`engine.parameter_gradients`):dE/dε_in、dE/dε_out、dE/d盐浓度、dE/dw、
  dE/d离子半径、dE/dT(线性 PB)、各离子 dE/dc(非线性 PB)。
- **求解失败返回值,不抛异常**:`grad_valid=False` 加状态码(`jaxpbsa.engine.result`)。需要
  strict 时调用 `raise_if_failed`。
- **诊断**(只报告):`engine.capabilities()`、`precision()`、`hvp_report`、`energy_grad_report`、
  `eggbox_report`、`error_report`。
- 自己传 `SolveConfig` 时要设 `use_mg=True`;2.0 的默认是 Jacobi,大网格上慢 5–6 倍。

| 能力 | 条件 |
|---|---|
| energy | 全部模型 |
| 力、参数梯度、JVP、VJP | 电荷映射与表面都至少 C¹(`spl2`/`spl4`) |
| HVP | 电荷映射 `spl4` 且表面 `spl4` |
| batched | `engine.energy_and_forces_batch`,逐样本状态 |
| periodic PB | 未实现(周期粒子静电用 `ParticleEngine`) |

同一层里还有以下模块,都走同样的隐式微分:

- `jaxpbsa.particle`——开放边界库仑、Ewald 参考、光滑 PME、晶胞导数;对 OpenMM 8.5.2 能量
  差 5e-10。公开封装:`ParticleEngine`。
- `jaxpbsa.polarization`——QEq 与诱导偶极出自同一个二次泛函,支持分组电荷约束和 Thole 阻尼。
  公开封装:`PolarizationEngine`。
- `jaxpbsa.functional.focus`——两层网格的 focusing 能量(`make_focus_energy`),用于细网格步长
  下的界面导数。
- `jaxpbsa.response`、`jaxpbsa.paths`、`jaxpbsa.inverse`——响应算符、参数路径导数、电荷/半径拟合。

**已知限制:网格伪力(egg-box)。** 伪力几乎全部来自介电表面。默认 h = 0.05 nm、w = 0.03 nm 时,
12 原子团簇上的伪力达几百 kJ/mol/nm,所以默认网格适合算能量,不适合算力。在自己的体系上用
`engine.eggbox_report` 实测。

完整用法、能量定义与限制见 [`docs/JAXPBSA_3_0_USAGE.md`](./docs/JAXPBSA_3_0_USAGE.md)。

## 2. APBS 兼容 PB 核心(`jaxpbsa.pb`、`jaxpbsa.apbs`)

直接运行 APBS 旧格式输入文件:

```bash
python -m jaxpbsa.apbs INPUT [--out DIR] [--fp32]
```

已支持并对拍 APBS 3.4.1 的有:`mg-manual`、`mg-auto`、`mg-dummy`;`lpbe`、一般离子组成的 `npbe`;
`srfm mol`/`smol`/`spl2`/`spl4`;`bcfl` zero/sdh/mdh/focus/map;`ion`;`chgm spl0`/`spl2`/`spl4`;
`calcenergy comps`;`calcforce`;`APOLAR`;`read parm flat`;`write` 的 `atompot`、介电图、离子可及度图
和派生图(`lap`、`edens`、`ndens`、`qdens`、`smol`、`sspl`、`vdw`、`ivdw`);以及对应的 `PRINT` 语句。
清单之外的输入会被拒绝,并指出未支持的选项。在已验收的算例上,电势与 APBS 的差约为峰值的
1e-6,能量差约 1e-3 kT;逐功能的容差见 RESULTS §24–§32。

Python 调用:

```python
from jaxpbsa.pb import PBParams, TripletSolver, make_frame_solver, make_grid

g  = make_grid(d["positions_A"][None], h=0.5, padding=20.0)
sv = make_frame_solver(g, d["radii"], PBParams(precond="auto"))
sv(coords, q, radii)                      # 单帧单物种(u_prev= 温启动)

tri = TripletSolver(traj, masses, d["radii"], d["receptor_idx"], d["ligand_idx"])
tri(coords, q)                            # ΔG_PB = G_C − G_R − G_L(+ margin_A)
```

- `pb.single_state`(`PBProblem`、`SolveConfig`、`solve_state`)用 PCG、MG-PCG、DST 或 Newton 解
  单态;`solve_state_diff` 另提供隐式梯度。
- `pb.forces`(`make_force_solver`)给出 gaussian + spl2/spl4 表面的坐标力;`components=True`
  返回 APBS 的 qf/db/ib/bc 分量。
- `pb.batch`(`plan_batches`、`solve_potential_batch`)把多个分子分组,一次编译服务全部。
- `pb.preconditioners` 提供 Jacobi、几何多重网格、Chebyshev 和 DST 预条件子。
- `formats` 读写 PQR 与 ASCII OpenDX。

功能清单与验收见 [`docs/JAXPBSA_2_0_APBS_FEATURES.md`](./docs/JAXPBSA_2_0_APBS_FEATURES.md);
现状与测试记录见 [`docs/JAXPBSA_2_0_STATE.md`](./docs/JAXPBSA_2_0_STATE.md)。

## 3. MM/PBSA(`jaxpbsa.online`、`jaxpbsa.mm`、`jaxpbsa.sa`)

```
ΔG_MM/PBSA  =  ΔE_MM  +  ΔG_PB  +  ΔG_SA          (−TΔS 不在范围内)
                 │         │         │
       受体–配体       线性 PB      γ·SASA + β
       Coulomb + LJ    求解器
```

用 binary SES 表面评分,网格非对称(复合物与受体 h = 0.5,配体在自己的紧 h = 0.25 盒求解),
每帧按质心加权居中。在 **S4**(Src SH2 + 磷酸酪氨酰肽,1835 原子;20 帧/10 ns)的相同帧上与
Amber `MMPBSA.py` 对过:

| 项 | MMPBSA.py | jaxpbsa | Δ |
|---|---|---|---|
| ΔE_coul (R–L) | −826.83 | −826.86 | 3.5e-5 rel |
| ΔE_LJ (R–L) | −44.66 | −44.66 | 4.4e-5 rel |
| **ΔG_PB** | **780.52** | **784.85** | **+0.55%** |
| **ΔG_SA** | −5.79 | −5.78 | 2.6e-4 rel |
| **ΔG_MM/PBSA** | **−96.75** | **−92.45** | +4.30 |

第二个体系(1YCR,MDM2–p53)同默认下 ΔG_PB 284.25 对 292.66(−2.9%)。剩下几个百分点尚未分解
(RESULTS §18.8);误差落在孤立配体的求解里——所以配体单独用紧网格。

**离线。** 体系准备一次经 `scripts/prep_*.py`,下游全部读钉死的工件——绝不直接读力场:

```python
from jaxpbsa.openmm_io import load_canonical

d = load_canonical()                      # 加载时校验 sha256
```

**在线**:MD 跑着的同时,在同一块 GPU 上算 ΔG(t)。

```python
import jaxpbsa
from jaxpbsa.online import OnlineMMPBSA, PBSAReporter

jaxpbsa.enable_compilation_cache()

az = OnlineMMPBSA(system, topology,
                  solute_idx,             # 溶剂化体系的全局索引
                  ligand_local_idx,       # 溶质切片后的局部索引
                  ref_coords_A,           # 热身帧(顺带跑自检)
                  pilot_coords_A=pilot)   # [T,N_solute,3] Å:定网格尺寸

sim.reporters.append(PBSAReporter(az, interval_steps=10000, solute_idx=solute_idx,
                                  out_csv="pbsa.csv"))
```

网格尺寸来自试点轨迹(或显式 `fluctuation_allowance=`);单帧会把 S4 低估 3.79 Å。MD 与 PBSA
共用一块 GPU 时,要在 OpenMM 创建 CUDA context 之前 `export XLA_PYTHON_CLIENT_PREALLOCATE=false`。
在同一块 GPU 上做后台分析,用 `jaxpbsa.online_async.AsyncPBSAReporter`,分析器跑在常驻 worker 里;
安装、积压处理与实测 MD 开销见 [`docs/ONLINE_SCHEDULING.md`](./docs/ONLINE_SCHEDULING.md)。
设计说明见 [`ONLINE_PLAN.md`](./ONLINE_PLAN.md)。

## 层间迁移

- **单位。** 3.0 用 nm、e、kJ/mol;2.0 和 1.0 用 Å、e,以及 kT(2.0)或 kcal/mol(1.0)。
  `System.from_angstrom(...)` 把 2.0 的输入转给引擎。
- **能量。** 3.0 报两态的 `U = ΔJ* − ΔW_out`;2.0 报 APBS 的单态量(如 ½ρᵀu)。两者差 O(h),
  不能逐位对比。
- **表面。** 3.0 只收 `spl2`/`spl4`。binary、fraction、gaussian 表面和 1.0 的评分路径都没有接入引擎。
- **求解器默认值。** `Engine` 用 MG,参考态用 DST 求解;2.0 的 `SolveConfig` 默认是 Jacobi。

## 安装

需要 Python ≥ 3.10。运行时依赖是 `numpy`、`jax`、`scipy`;在线模式与体系准备另需 OpenMM 与 mdtraj:

```bash
pip install -e ".[openmm,traj,test]"
# JAX CUDA wheel 见 https://jax.readthedocs.io(如 pip install -U "jax[cuda]")
```

`import jaxpbsa` 会打开 `jax_enable_x64`,因为归约要用 fp64。测过的组合只有 Python 3.12.13、
jax/jaxlib 0.10.2、numpy 2.4.6、scipy 1.18.1、OpenMM 8.5.2、mdtraj 1.11.1
([USAGE §9](./docs/JAXPBSA_3_0_USAGE.md));其他版本不作承诺。

## 测试

全套测试要用没入库的 `data/prepared/`、`experiments/` 下的冻结问题集和本机 APBS 3.4.1,所以托管 CI
跑不了。发布前在本机跑:

```bash
bash scripts/ci_local.sh     # 2.0 回归(27 个文件)+ 3.0 全套 tests/test_v3_*.py
```

最近一次记录:2.0 回归 258 passed;3.0 全套 106 passed、1 skipped(`experiments/2026-12-06_ci/summary.txt`)。

## 性能

可微引擎,RTX 5090,`scripts/benchmark_v3.py`(能量+力 / HVP):

| 体系 | 网格 | fp64 | fp32 | 峰值显存 fp64 / fp32 |
|---|---|---|---|---|
| 偶极子 | 33³ | 3.0 / 5.5 ms | 1.8 / 3.3 ms | 0.21 / 1.03 GB |
| S4 配体(180 原子) | 97³ | 12.4 / 30.5 ms | 3.8 / 7.6 ms | 0.69 / 1.05 GB |
| S4 复合物(1835 原子) | 161×161×193 | 114.5 / 245 ms | 19.3 / 42.4 ms | 5.24 / 2.07 GB |

fp32 对 fp64 的差:能量 ≤ 2.2e-6,力 ≤ 2.7e-5(相对最大力),远小于网格离散误差。

MM/PBSA 评分路径:

| 测量 | 数字 | 备注 |
|---|---|---|
| 单物种 PB 求解,端到端 | 68.3 ms(2080 Ti)/ 29.0 ms(5080) | S4,h = 0.5,fp32;结果逐位一致 |
| 完整 ΔG_PB(C + R + L) | ~210 ms/帧(2080 Ti) | 非对称默认,轨迹帧 |
| 在线端到端(含 MD,单卡) | 128.7 ms/帧(5080) | RESULTS §18.15 |
| 对 Amber `MMPBSA.py` | 在线/延迟口径 17.9× | 吞吐持平仅当 Amber 独占全部 40 核(§13) |

评分路径用 fp32 数组 + fp64 归约,在 2080 Ti 与 5080 上产出**逐位一致**的 ΔG_PB(+885.405)、迭代数与
真残差(RESULTS §0.2)。不要引用"26×加速"——那是与单核 `MMPBSA.py` 比,不是任何人的实际用法(§13)。

## 目录

```
jaxpbsa/
  engine/        Engine、Grid、System、pb_model、状态码(3.0 公开 API)
  functional/    离散、能量项、PBModel、表面、focusing
  autodiff/      包络力、隐式解、HVP、参数梯度
  particle/      库仑、Ewald 参考、PME、邻居表、晶胞导数
  polarization/  QEq、诱导偶极、周期 QEq、QEq + PB
  response/ paths/ inverse/ diagnostics/
  pb/            单态核心、表面、算子、PCG、多重网格、DST、力、边界、focus、批处理、能量(LPB + NPB)
  apbs/          APBS 输入、图、运行入口、APOLAR、派生场
  formats/       PQR、ASCII OpenDX、flat 参数文件
  mm/ sa/        受体–配体 Coulomb + LJ 交叉项;Shrake–Rupley SASA
  openmm_io/     参数提取、radii、load_canonical
  online.py online_async.py   在线入口,同步与异步 reporter
scripts/
  prep_s4.py, prep_1ycr.py, prep_pdb25.py   体系准备 → 钉死工件
  benchmark.py, benchmark_v3.py, profile_stages.py, profile_pb2.py   基准
  apbs_compare.py, crl.py, validate_mmpbsa.py   对 APBS / MMPBSA.py 并排对照
  ci_local.sh
data/prepared/
  S4_complex.cif + S4_system.xml + S4_meta.json   钉死的规范工件(sha256)
```

体系准备(`prep_*.py`)是一次性转换器:断链 PDB 记录、力场、加氢都是它一个人的问题。工件钉死而不
重推导,因为 `Modeller.addHydrogens` 在 OpenMM 版本间不确定;两次跑曾差 RMSD 0.78 Å,足以移动 G_PB
54 kcal/mol。

## 文档

- [`RESULTS.md`](./RESULTS.md)——全部测量;机器无关与机器相关的分开。
- [`CHANGELOG.md`](./CHANGELOG.md)——改动、bug 修复及其背后的决定。
- [`docs/JAXPBSA_3_0_USAGE.md`](./docs/JAXPBSA_3_0_USAGE.md)——引擎用法、能量定义、能力、限制、基准。
- [`docs/JAXPBSA_3_0_STATE.md`](./docs/JAXPBSA_3_0_STATE.md)、
  [`docs/JAXPBSA_2_0_STATE.md`](./docs/JAXPBSA_2_0_STATE.md)——已做、已测、未做。
- [`JAXPBSA_3.0_DESIGN.md`](./JAXPBSA_3.0_DESIGN.md)、[`docs/JAXPBSA_2_0_DESIGN.md`](./docs/JAXPBSA_2_0_DESIGN.md)、
  [`DESIGN.md`](./DESIGN.md)、[`ONLINE_PLAN.md`](./ONLINE_PLAN.md)——设计与理由。
- [`docs/README-2026-09.md`](./docs/README-2026-09.md)、
  [`docs/archive/README-2026-11.md`](./docs/archive/README-2026-11.md)——之前的 README。

**已被测量否掉的方向**(没有新证据别再试,RESULTS §10):批处理(生产网格尺寸下净亏)、温启动当卖点
(1.07×)、MG 粗扫调参、形态学球分解、GB 作为 PB 验证参照(GB 本来就是 PB 的近似——一致证明不了任何事)。

## 稿件与复现

工作稿([审阅稿 v0.8](docs/ONLINE_MMPBSA_PAPER_DRAFT.md))及其 [SI(v0.6)](docs/ONLINE_MMPBSA_PAPER_SI_DRAFT.md)
覆盖三层。尚未投稿,公开数据存档也未发布。本地能重新生成的:

```bash
# CPU 报告核对 + 2026-11 收口的五张图;不用 JAX,不做 MD
python scripts/reproduce_paper.py --out experiments/2026-11-06_paper_closeout/reproduction
python scripts/analyze_ppi_r4.py      # 从已有 PPI CSV/JSON 复现 MDM2–PMI 统计
```

完整的 MD/PBSA 再生成需另行保留的输入、轨迹与逐帧记录。入口与范围见
[`docs/PAPER_REPRODUCIBILITY.md`](./docs/PAPER_REPRODUCIBILITY.md);2026-11 的收口记在
[`docs/PAPER_CLOSEOUT_20261106.md`](./docs/PAPER_CLOSEOUT_20261106.md)。

## 许可

[MIT](./LICENSE) © 2026 Cedrus810。
