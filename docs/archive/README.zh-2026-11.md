# JAXPBSA

[**English →**](README.md)

用 JAX 在 GPU 上做 Poisson–Boltzmann / MM-PBSA 结合能分析。两种模式:

- **offline**——对 OpenMM 轨迹批处理:逐帧 `ΔG_PB = G_C − G_R − G_L`;
- **online**——MD 跑着的同时,在同一块 GPU 上逐帧算 ΔG_MM/PBSA(t)。

**状态:研究代码,本地稿件/审阅包已交付。** 实测结果与范围记在 [`RESULTS.md`](./RESULTS.md)。不同测量有不同的复现入口:`scripts/benchmark.py` 覆盖求解器基准,[论文复现指南](docs/PAPER_REPRODUCIBILITY.md) 覆盖归档报告与图表。[正文](docs/ONLINE_MMPBSA_PAPER_DRAFT.md)、[SI](docs/ONLINE_MMPBSA_PAPER_SI_DRAFT.md) 与 [收尾记录](docs/PAPER_CLOSEOUT_20261106.md) 使用修正后的 BRD4 v2 数据。

```bash
# CPU 报告核对 + 论文五图;不做分子计算,不 import JAX
python scripts/reproduce_paper.py --out experiments/2026-11-06_paper_closeout/reproduction
```

该入口只需 numpy、scipy、matplotlib。精简本地审阅包冻结了源码与报告;完整 MD/PBSA 再生成需另行保留的输入、轨迹与逐帧记录。公开数据存档尚未发布。

工作区正文/SI 现为 v0.4,新增独立的 [MDM2–PMI 补充](experiments/2026-11-13_ppi_closeout/report.md)。用 `python scripts/analyze_ppi_r4.py` 复现其统计、数值诊断、修正后的诊断时钟映射与附图;它只读已有 PPI CSV/JSON 输入;11 月 6 日审阅包保留 v0.2。

**PPI 稿件收口（2026-11-16）：** BioEmu2 起点对照已完成（48 × 20 ns 副本，91,200 帧离线评分，0 帧数值标记），并纳入正文/SI v0.4。主评分 Spearman ρ 从旧起点 0.476 变为 0.571，两组都是 20/28 对排序一致；未做新旧差值检验。新队列 MD ΔSASA 点估计为 0.619，换起点和 PBSA 的排序增益均未建立。见[运行记录与源表](experiments/2026-11-14_ppi_bioemu2_starts/README.md)及 SI S8。新队列缺失基线、C/R 数值分辨率和 P12Q 姿态证据保留为限制；后续计算移至本轮稿件收口之后。

## 算什么

```
ΔG_MM/PBSA  =  ΔE_MM  +  ΔG_PB  +  ΔG_SA          (−TΔS 不在范围内)
                 │         │         │
       受体–配体       线性 PB      γ·SASA + β
       Coulomb + LJ    求解器
```

在相同帧上与 Amber `MMPBSA.py` 对过。**S4**(Src SH2 + 磷酸酪氨酰肽,1835 原子;20 帧/10 ns;现行默认 C/R h = 0.5、配体 h = 0.25):

| 项 | MMPBSA.py | jaxpbsa | Δ |
|---|---|---|---|
| ΔE_coul (R–L) | −826.83 | −826.86 | 3.5e-5 rel |
| ΔE_LJ (R–L) | −44.66 | −44.66 | 4.4e-5 rel |
| **ΔG_PB** | **780.52** | **784.85** | **+0.55%** |
| **ΔG_SA** | −5.79 | −5.78 | 2.6e-4 rel |
| **ΔG_MM/PBSA** | **−96.75** | **−92.45** | +4.30 |

第二个体系(1YCR,MDM2–p53)同默认下 ΔG_PB 284.25 对 292.66(−2.9%);剩下几个百分点尚未分解(RESULTS §18.8)。静电是尖锐端:两个 ~800 kcal/mol 的数相消到几个百分点,误差全部落在孤立配体的求解里(`δΔG_PB ≈ −δG_L`)——所以配体单独用紧网格。

## 特性

- **线性 PB**,规则网格上的 matrix-free PCG;几何多重网格只作 CG **预条件子**(独立 MG 在生产级 1:80 介电跳变处发散);均匀介电参考方程用 **DST 精确求解**。
- **fp32 数组 + fp64 归约**——跨 GPU 逐位一致的 ΔG_PB 与迭代数。
- **介电模型**(`PBParams(surface=...)`):`binary` SES(默认)、`fraction`(level-set)、`gaussian`(DelPhi)、`gaussian_gap`(非均匀 Gaussian PB,对齐 JCP 545 (2026) 114452),以及**非线性 PB**(`nonlinear=True`,阻尼 Newton + 凸能量 Armijo 线搜索)。
- **默认非对称网格**:C/R 共享一个 h = 0.5 盒,配体在自己的紧 h = 0.25 盒求解。
- **每帧按质心加权居中**——刚体漂移不再扫过子网格相位(±9 kcal/mol 量级,RESULTS §15.4)。
- **非极性项**用 JAX Shrake–Rupley SASA。
- **在线模式**:试点轨迹定网格、逐帧居中、逐帧边界余量守卫、OpenMM reporter 写 CSV。

## 安装

需要 Python ≥ 3.10、CUDA 后端的 JAX,在线模式/体系准备另需 OpenMM 与 mdtraj:

```bash
pip install -e ".[openmm,traj,test]"
# JAX CUDA wheel 见 https://jax.readthedocs.io(如 pip install -U "jax[cuda]")
```

## 用法

**离线**(体系准备一次经 `scripts/prep_s4.py`,下游全部读钉死的工件——绝不直接读力场):

```python
from jaxpbsa.openmm_io import load_canonical
from jaxpbsa.pb import PBParams, TripletSolver, make_frame_solver, make_grid

d   = load_canonical()                    # 加载时校验 sha256
tri = TripletSolver(traj, masses, d["radii"],          # traj [T,N,3] Å(或单帧)
                    d["receptor_idx"], d["ligand_idx"])  # 网格由它定尺寸
tri(coords, q)                            # dict: ΔG_PB = G_C − G_R − G_L(+ margin_A)

# 单物种构件
g  = make_grid(d["positions_A"][None], h=0.5, padding=20.0)
sv = make_frame_solver(g, d["radii"], PBParams(precond="auto"))
sv(coords, q, radii)                      # 单帧单物种(u_prev= 温启动)
```

**在线**(运行中的模拟算 ΔG(t);设计见 [`ONLINE_PLAN.md`](./ONLINE_PLAN.md)):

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

在线网格尺寸来自数据而非魔法 padding:每轴半展幅 = 试点帧上 max|x − COM| + reach + 1.0·κ⁻¹。必须给试点轨迹(或显式 `fluctuation_allowance=`)——单帧会把 S4 低估 3.79 Å(RESULTS §16.9)。逐帧标记阈值独立且物理(0.1·κ⁻¹,该处实测 ΔG_PB 边界误差仍 ≤ 0.073 kcal/mol,§18.17)。MD 与 PBSA 共用一块 GPU 时:`export XLA_PYTHON_CLIENT_PREALLOCATE=false`,否则 OpenMM 的 CUDA context 起不来。

在同一块 GPU 上做后台分析时,用常驻 worker 构造分析器,而不是从 MD 回调里调:

```python
from jaxpbsa.online_async import AsyncPBSAReporter

with AsyncPBSAReporter.from_system(
    system, topology, solute_idx, ligand_local_idx, ref_coords_A,
    interval_steps=25000,
    analyzer_kwargs={"pilot_coords_A": pilot},
    out_csv="pbsa.csv",
    mps_thread_percentage=30, mps_priority=1,
) as reporter:
    sim.reporters.append(reporter)
    sim.step(production_steps)
```

此示例需在**创建 OpenMM CUDA Context 之前**启用 NVIDIA MPS。线程限制与优先级只作用于 PBSA 进程;reporter 保持 MD 回调轻量,worker 负责刷盘 CSV。`close()`(上下文管理器退出也会调)排空已接受的帧;超时可重试,退出默认 60 s 超时、不杀活跃 worker。队列满默认抛错而不是静默丢样本。省略两个 MPS 选项即为普通进程异步,不宣称资源限制。

单卡调度(安装、积压/错误处理、同步/异步争用基准)见 [ONLINE_SCHEDULING](docs/ONLINE_SCHEDULING.md)。5000 步间隔下的历史 MD 开销(S4,每配置一跑):RTX 2080 Ti,50k 步(RESULTS §18.22):同步 15% → MPS 30% 约 10%(最大延迟 0.68 s);RTX 4090,200k 步(§18.23):同步 11.8% → MPS 30% 3.9%(最大延迟 0.20 s)。无限制异步在这些 S4 跑中重叠很少(比同步 +1–1.5%);以上均为配置相关观察。对齐生产口径的 Hou/RTX 3090 测试(RESULTS §20.8)在默认网格下测得 3.2–5.4% 开销、h0.4 下 7.5–11.6%,每 10 ps 一次。模式间差异与初始化顺序效应相当;不宣称稳定的调度赢家。

```bash
python scripts/benchmark.py --csv out.csv   # h × {fp32,fp64} × {jacobi,mg,auto}
python scripts/crl.py                       # ΔG_PB,C/R 0.5 + L 0.25(现行默认)
python scripts/profile_stages.py 0.5 32     # 分阶段计时
pytest -q
```

## 性能

| 测量 | 数字 | 备注 |
|---|---|---|
| 单物种 PB 求解,端到端 | 68.3 ms(2080 Ti)/ 29.0 ms(5080) | S4,h = 0.5,fp32;结果逐位一致 |
| 完整 ΔG_PB(C + R + L) | ~210 ms/帧(2080 Ti) | 非对称默认,轨迹帧 |
| RTX 5090 上 binary 表面 | 59.1 / 53.8 ms/帧 | S4 / 1YCR(RESULTS §18.14) |
| 在线端到端(含 MD,单卡) | 128.7 ms/帧(5080) | §18.15 |
| 对 Amber `MMPBSA.py` | 在线/延迟口径 17.9× | 吞吐持平仅当 Amber 独占全部 40 核(§13) |

同一份代码在 2080 Ti 与 5080 上产出**逐位一致**的 ΔG_PB(+885.405)、迭代数与真残差(RESULTS §0.2)。不要引用"26×加速"——那是与单核 `MMPBSA.py` 比,不是任何人的实际用法(§13)。

## 目录

```
jaxpbsa/
  pb/          网格、电荷、表面(binary/fraction/gaussian/gaussian_gap)、
               算子、求解器(PCG)、多重网格、DST、能量(LPB + NLPB)
  mm/          受体–配体 Coulomb + LJ 交叉项
  sa/          非极性项——JAX Shrake–Rupley(zsasa 仅测试参照)
  openmm_io/   参数提取、radii、load_canonical
  benchmark/   分阶段计时
  online.py    在线入口:固定网格 + 逐帧质心居中 + reporter
scripts/
  prep_s4.py, prep_1ycr.py, prep_pdb25.py   体系准备 → 钉死工件
  benchmark.py, profile_stages.py           基准 / 分阶段计时
  crl.py, validate_mmpbsa.py                ΔG_PB 与 MMPBSA.py 并排对照
  online_overhead.py, fit_grid.py           在线争用;试点定网格
  run_s4_md.py, analyze_md.py, warm_start.py, gpu_bench.py, …
data/prepared/
  S4_complex.cif + S4_system.xml + S4_meta.json   钉死的规范工件(sha256)
```

体系准备(`prep_*.py`)是一次性转换器——断链 PDB 记录、力场、加氢都是它一个人的问题。工件钉死而不重推导,因为 `Modeller.addHydrogens` 在 OpenMM 版本间不确定:两次跑曾差 RMSD 0.78 Å,足以移动 G_PB 54 kcal/mol。

## 文档

- [`RESULTS.md`](./RESULTS.md)——全部测量;机器无关与机器相关的分开。
- [`CHANGELOG.md`](./CHANGELOG.md)——13 个静默正确性 bug、8 条方法学教训、6 条被实测推翻的设计预测。
- [`DESIGN.md`](./DESIGN.md)——设计决策与理由。
- [`ONLINE_PLAN.md`](./ONLINE_PLAN.md)——在线模式设计与决策。
- [`docs/README-2026-09.md`](./docs/README-2026-09.md)——上一版 README(快照)。

**已被测量否掉的方向**(没有新证据别再试,RESULTS §10):批处理(生产网格尺寸下净亏)、温启动当卖点(1.07×)、MG 粗扫调参、形态学球分解、GB 作为 PB 验证参照(GB 本来就是 PB 的近似——一致证明不了任何事)。

## 许可

[MIT](./LICENSE) © 2026 Cedrus810。
