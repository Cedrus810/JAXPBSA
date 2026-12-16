# JAXPBSA 3.0 用法（P0）

2026-12-05 · 对应总稿 `JAXPBSA_3.0_DESIGN.md` §13、§20 与细化稿 `docs/JAXPBSA_3_0_DESIGN_DETAIL.md`。2.0 的接口（`jaxpbsa.pb`、`jaxpbsa.apbs`）不变，继续可用。

## 1. 最小例子

```python
import jax
import numpy as np
from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.pb.single_state import SolveConfig

system = System.create(positions=np.array([[-0.2, 0.0, 0.0], [0.2, 0.0, 0.0]]),   # nm
                       charges=[1.0, -0.6], radii=[0.18, 0.16])                   # e, nm
grid = Grid(origin_nm=(-0.8, -0.8, -0.8), shape=(33, 33, 33), spacing_nm=0.05)
model = pb_model(eps_in=2.0, eps_out=78.54, salt_molar=0.15, boundary="sdh")       # 线性 PB
# 非线性：pb_model(2.0, ions=((1, 0.15), (-1, 0.15)), boundary="zero")
engine = Engine(model, grid, max_radius_nm=0.18, solver=SolveConfig(tol=1e-8, max_iter=20000))

out = engine.energy_and_forces(system)    # 能量 kJ/mol、力 kJ/mol/nm、dE/dq、dE/dradii、grad_valid、状态码
hv = engine.hvp(system, np.ones((2, 3)))  # 坐标 Hessian–向量积，kJ/mol/nm²；可带前导批维
e = engine.energy(system)                 # 同一能量，可直接 jax.grad（经隐式解）
f = -jax.grad(lambda r: engine.energy(system.replace(positions=r)))(system.positions)
```

## 2. 单位与能量定义

- 输入：长度 nm，电荷 e。输出：能量 kJ/mol（= kcal/mol × 4.184），电势场 kT/e。kT 沿用 2.0 的 `KT_TO_KCAL`，与 2.0 和论文数值一致（D1/D2）。
- 能量是两态反应场能 **U = ΔJ* − ΔW_out**：溶剂态（模型的 ε_in/ε_out、电解质、边界）减参考态（均匀 ε_in、无电解质、库仑边界；溶剂态边界为 `zero` 时参考态也为 `zero`）。
  - J* 是离散泛函的驻值（只含盒内场能）；W_out 是边界模型的场在盒外的能量。非零边界时不能省略 W_out（Born 离子差 28%，细化稿 §2.3 2026-12-05 修订）。
  - U 与 2.0 的 ½ρᵀΔu 只差 O(h) 离散差（h=0.025 nm 时 0.15%）。
- 力用包络定理（每次 2 次求解）；`jax.grad(engine.energy)` 走伴随（4 次），两者一致到 1e-11。

## 3. 能力（`engine.capabilities()`）

| 能力 | 条件 |
|---|---|
| energy | 全部模型 |
| forces、parameter_grad、jvp、vjp | 电荷映射与表面都至少 C¹（spl2/spl4） |
| hvp | 电荷映射 spl4 且表面 spl4（C³）；否则 `engine.hvp` 抛 ValueError |
| batched | 与 forces 相同：`engine.energy_and_forces_batch(system)`（字段带前导批维，逐样本状态与 `grad_valid`；2026-12-05 整体收口） |
| periodic | 模型 `boundary="periodic"` 时为 True（周期 PB，2026-12-16 起，见 §12）；周期粒子静电另用 `ParticleEngine`（§7） |
| distributed | 未实现（False） |
| parameter_grad（模型参数） | `engine.parameter_gradients(system)`：dE/dε_in、dE/dε_out；dE/dw、dE/d离子排除半径（kJ/mol/nm）；线性盐时 dE/d盐浓度（kJ/mol/M）与 dE/dT（kJ/mol/K，T 只经 κ² 进入线性 PB）；非线性 PB 时各离子 dE/dc（只在电中性方向上有物理意义）。包络、每次 2 次求解。对差分 ≤ 7.5e-8（相对） |
| precision | `engine.precision()`：请求的/实际的 dtype、x64 开关、是否被截断（x64 关闭时 float64 会被截成 float32，这里如实报告） |

模型只收 `chgm ∈ {spl2, spl4}`、`srfm ∈ {spl2, spl4}`（默认 spl4，D3）。binary/fraction/gaussian 表面在 2.0 路径里，不进 3.0。spl4 表面按七次 smoothstep 的 t 形式稳定求值，与 APBS `srfm spl4` 同一模型，只差 APBS 写法的求值噪声（≤ 1.2e-7）。

误差分项：`engine.error_report(system)` 分别估计求解残差、网格噪声（egg-box）、网格分辨率（2h）、边界模型敏感度（sdh ↔ mdh）、浮点（fp64 ↔ fp32），每项给出方法，不合成总误差（总稿 §16.4）。实测在默认设置下网格项比其余各项大 2–5 个数量级（`experiments/2026-12-05_jaxpbsa3_error_report/README.md`）。每次调用约 70 s（CPU，小体系）。

求解失败时不抛异常：`grad_valid=False`、`status` 为状态码（`jaxpbsa.engine.result`：CONVERGED/MAX_ITER/STAGNATED/NONFINITE/LINESEARCH_FAIL/UNSTABLE）。需要 strict 时调用 `result.raise_if_failed`。HVP 的切线求解精度用 `engine.hvp_report(system, t)` 查看（两态切线方程相对残差与前向有效标志）。

## 4. 已知限制

- 表面平滑偏差：spl4 表面相对尖锐界面的偏差 ≈ a·w + c·w²。电荷靠近界面时二次项大，所以用 w → 0 外推比较解析值时至少要三档 w。也可以直接用 `jaxpbsa.diagnostics.smoothed_sphere_energy`（平滑球一维精确解）在同一个 w 下比较：3D 引擎与它差 0.03–0.04%（h = 0.0625 Å）。见 `experiments/2026-12-05_jaxpbsa3_kirkwood/README.md`。
- `jax.grad(engine.energy)` 的伴随求解状态用 `engine.energy_grad_report(system)` 查看（显式再解一次，修正项应等于隐式梯度 − 包络梯度）；HVP 的切线残差用 `hvp_report`。包络力不需要伴随求解。
- padding 原子的坐标在内部取第一个真实原子的坐标（sdh 多极中心是坐标范围中点），力与 HVP 已按链式法则还原。
- 求解器：`Engine` 默认 `SolveConfig(tol=1e-8, max_iter=20000, use_mg=True)`。自己传 `SolveConfig` 时记得设 `use_mg=True`，因为 2.0 的默认是 Jacobi，大网格上会慢 5–6 倍。
- 精度：Reference64（默认）与 Fast32（`Engine(..., dtype=jnp.float32)`，配合 tol 1e-5；输入用 float32）。Fast32 实测（CPU）：能量相对 ≤ 5.6e-7，力 / max|F| ≤ 2.4e-5；场和求解是 fp32，W_out 盒面求积是 fp64，所以能量输出是 float64。Mixed 不做：5090 实测 Fast32 力误差 ≤ 8e-5（相对最大力），远小于网格离散误差。见 `experiments/2026-12-05_jaxpbsa3_consolidation/README.md`。
- **egg-box（网格伪力）**：伪力几乎全部来自介电表面。默认 h = 0.05 nm、w = 0.03 nm 时伪力 RMS 130–210、最大 680 kJ/mol/nm（12 原子团簇），只适合算能量（伪能量约 0.3%）。要求伪力 RMS < 10 kJ/mol/nm 时，w = 0.03 nm 需要 h ≈ 0.0125 nm。加大 w 只在细网格上有效，而且会大幅改变能量（w 是模型参数）。完整的 (h, w) 表见 `experiments/2026-12-05_jaxpbsa3_eggbox/README.md`。在自己的体系上用 `engine.eggbox_report(system)` 实测。
- 温度：`pb_model(..., temperature_K=...)`（2026-12-16 起，见 §12）；focusing（`functional/focus.py`）仍只支持 298.15 K，其他温度会报错。
- GPU 基准只在 RTX 5090（和 183 的 2080 Ti 冒烟、剖析）上测过；Mixed 精度不做（Fast32 误差远小于网格离散误差，见 `experiments/2026-12-05_jaxpbsa3_gpu/README.md`）。

## 5. 总稿 §20 最低成功定义的对应

| §20 要求 | 状态 | 证据 |
|---|---|---|
| 独立构造 Poisson / LPB / NPB 模型 | ✅ `pb_model`（无盐 / `salt_molar` / `ions`） | `tests/test_v3_m03_m04.py`、`test_v3_m09.py` |
| CPU 或 GPU 上收敛的静电势和反应场能量 | ✅ CPU fp64；GPU（RTX 5090，MG + DST 参考态）fp64 与 fp32，S4 复合物 energy+forces 114.5 / 19.3 ms（§6） | `experiments/2026-12-05_jaxpbsa3_m09/benchmark_cpu.json`、`experiments/2026-12-05_jaxpbsa3_gpu/README.md` |
| 与同一离散泛函一致的力、梯度、HVP | ✅ 力/参数梯度 vs 中心差分 ≤ 1.6e-8；HVP vs 力差分 ≤ 4e-7；Hessian 对称 7e-14 | `test_v3_m06.py`、`test_v3_m07.py`、`test_v3_m08.py` |
| 查看求解与微分可靠性 | ✅ 状态码、`grad_valid`、相对残差、`capabilities()`、`precision()`；切线求解残差 `hvp_report`；伴随状态 `energy_grad_report`；误差分项 `error_report`、`eggbox_report` | `test_v3_m03_m04.py`、`test_v3_m09.py` |
| 原有 PBSA 工作流仍可运行 | ✅ 2.0 只改了 `pb/boundary.py` 两处（fp64 取值逐位不变）；2.0 全套回归 2026-12-06 重跑 258 passed，同 M00 | `docs/JAXPBSA_3_0_M00_BASELINE.md`、`experiments/2026-12-06_jaxpbsa3_tails/pytest_2_0_regression.log` |
| 物理测试（总稿 §16.1） | ✅ 变系数制造解（3.0 `Lowered.solve`，PCG+MG 与 DST，观测阶 2.00）；Born、Kirkwood、DH、NPB 弱场与充电积分；介电平板（镜像电荷解析解，观测阶 1.99）；周期中性/带电体系（粒子静电，M10）；QEq 约束体系、诱导偶极（M11）。周期 PB 与 Neumann 2026-12-16 起支持（§12） | `test_v3_physics.py`、`test_v3_m05.py`、`test_v3_m07.py`、`test_v3_m10.py`、`test_v3_m11.py` |

## 6. 基准（`scripts/benchmark_v3.py`，默认开 MG；参考态用 DST）

2026-12-05 两次更正：
- 此前的 3.0 计时都是 Jacobi PCG（2.0 `SolveConfig` 默认 `use_mg=False`），现在 `Engine` 默认开 MG；
- 参考态（均匀介电、无盐）改用 DST 直接解，状态由真残差判定。

来源：5090 列为 2026-12-06 重测（参考态库仑边界改用闭式导数之后，`experiments/2026-12-06_jaxpbsa3_tails/fulda_5090/`），口径与 2026-12-05 相同；12-05 的数字见 `experiments/2026-12-05_jaxpbsa3_gpu/README.md`。

| 体系 | 网格 | 181 CPU fp64 energy+forces / HVP | 5090 fp64 energy+forces / HVP | 5090 fp32 energy+forces / HVP | 5090 峰值显存 fp64 / fp32 |
|---|---|---|---|---|---|
| dipole | 33³ | 0.20 / 0.26 s（PCG 参考态） | 3.0 / 5.5 ms | 1.8 / 3.3 ms | 0.21 / 1.03 GB |
| S4 配体（180 原子） | 97³ | 1.35 / 2.71 s（PCG 参考态） | 12.4 / 30.5 ms | 3.8 / 7.6 ms | 0.69 / 1.05 GB |
| S4 复合物（1835 原子） | 161×161×193 | — | 114.5 / 245 ms | 19.3 / 42.4 ms | 5.24 / 2.07 GB |

- fp32 对 fp64 的误差：能量 ≤ 2.2e-6（相对），力 ≤ 2.7e-5（相对最大力）。
- 批量（`energy_and_forces_batch`，fp32，5090）：
  - S4 配体 B = 8 时每样本 3.3 ms，约 0.19 GB/样本；
  - S4 复合物每样本约 26.5 ms，批量不提速，约 1.25 GB/样本。
- 2026-12-06 起，参考态库仑边界改用闭式导数（`functional/coulomb_fast.py`）。S4 复合物上，5090 energy+forces fp64 168 → 114.5 ms、fp32 25.5 → 19.3 ms；同一进程新旧交替对照 fp32 25.7 → 19.5 ms。2080 Ti 上 fp32 90.0 → 75.1 ms。见 `experiments/2026-12-06_jaxpbsa3_tails/README.md` §4。

## 7. 粒子静电（P1 M10，`jaxpbsa.particle`）

内部单位 Å、e、kcal/mol。晶胞 `box` 是 3×3 行向量矩阵（行 = 晶格矢量，可三斜）。公开单位（nm、kJ/mol）的封装是 `jaxpbsa.engine.ParticleEngine`：

```python
from jaxpbsa.engine import ParticleEngine, System
pe = ParticleEngine("pme", mesh=(48, 48, 48), alpha_per_nm=3.5, cutoff_nm=0.9, order=6)
out = pe.energy_and_forces(System.create(pos_nm, q, radii_nm_unused), cell_nm)   # kJ/mol、kJ/mol/nm
cg = pe.cell_gradient(system, cell_nm)                                           # kJ/mol/nm 与应变导数 kJ/mol
```

下面是内部单位的直接用法：

```python
import jax
jax.config.update("jax_enable_x64", True)
from jaxpbsa.particle import PME, Exclusions, cell_gradient, coulomb_open, ewald_reference

ex = Exclusions.create([[0, 1], [0, 2]], scale=[0.0, 1 / 1.2])   # 完全排除、1-4 缩放
e_open = coulomb_open(coords, q, ex)                              # 开放边界，分块 O(N²)
pme = PME(mesh=(48, 48, 48), alpha=0.35, cutoff=9.0, order=6)     # FFT 形状、阶数、α、截断为静态量
out = pme.energy(coords, q, box, ex)          # 各项 + energy、overflow、n_pairs、cutoff_ok、cutoff_jump_bound
forces = -jax.grad(lambda x: pme.energy(x, q, box, ex)["energy"])(coords)
cg = cell_gradient(lambda x, b: pme.energy(x, q, b, ex)["energy"], coords, box)  # ∂E/∂box、应变导数
nl = pme.neighbor_pairs(coords, box, skin=1.0)                    # 复用邻居表：pme.energy(..., nlist=nl)
```

- 约定：排除对按"全对能量 − Σ(1 − s)kq_iq_j/r"处理，与 OpenMM 的 exceptions 一致；净电荷用均匀中和背景 −kπQ²/(2Vα²)；`surface_eps=None` 为 tin-foil。
- 实空间只取最小像，要求 r_c ≤ 最小垂直宽度/2，不满足时 `cutoff_ok=False`（不拦运行）。邻居表容量不够时 `overflow=True`，能量缺项但照常返回。
- 邻居表：`neighbor_pairs`（稠密 O(N²)，可在 jit 内）或 `cell_neighbor_pairs(coords, box, cutoff, capacity, cell_capacity=None)`（单元格 O(N)，box 要是具体值）。建好后用 `pme.energy(..., nlist=…)`。
- `ewald_reference` 是稠密显式求和，只给小体系（N ≤ 几十）做参考。
- 精度：PME（α = 0.65，r_c = 5.5 Å，K32，p = 8）对参考能量 5.5e-8；参考对 OpenMM 5e-10。见 `experiments/2026-12-05_jaxpbsa3_m10/README.md`。

## 8. 电荷平衡与诱导偶极（P1 M11，`jaxpbsa.polarization`）

内部单位 Å、e、kcal/mol；χ、V 用 kcal/mol/e，η 用 kcal/mol/e²，σ 用 Å，α 用 Å³，外场 E 用 e/Å²。公开单位的封装是 `jaxpbsa.engine.PolarizationEngine`：参数用 `PolarizationEngine.params(n, chi=kJ/mol/e, eta=kJ/mol/e², sigma_nm=…, alpha_nm3=…, e_ext=kJ/mol/(e·nm))`，`energy_and_forces(positions_nm, params, group_charges)` 返回 kJ/mol、kJ/mol/nm、q、mu（e·nm）、lambda（kJ/mol/e）。

```python
from jaxpbsa.polarization import PolModel, PolParams, make_energy, make_energy_force, solve, solve_dense

m = PolModel(charges=True, dipoles=True, damping="gaussian", groups=(0, 0, 0, 1, 1, 1))  # 每个位点的分子号
p = PolParams.create(n, chi=chi, eta=eta, sigma=sigma, alpha=alpha, e_ext=E, v_ext=V)
r = solve(m, coords, p, Q=jnp.zeros(2))          # r.z = (q, μ)，r.status（UNSTABLE = 约化 Hessian 不正定）
out = make_energy_force(m)(coords, p, Q)         # 包络：energy、forces、q、mu、lambda（组化学势 = dE/dQ）
e = make_energy(m)                               # 穿过隐式解，jax.grad / jax.jvp(jax.grad) 都可用
```

- 泛函定义见 `polarization/functional.py` 的文件头。η 是总硬度（含自能），核函数只作用于不同位点。
- 不稳定（QEq 硬度不足、点偶极极化灾难）返回 `status = UNSTABLE`、`grad_valid = False`，不抛异常。
- `PolModel(..., dipole_damping="thole", thole_a=0.39)`：电荷–偶极与偶极–偶极块用 Thole 指数阻尼（AMOEBA 式），仍出自同一个泛函。
- `PeriodicQEq(model, pme)`：周期 QEq（PME + 高斯近程修正），`energy_and_forces(coords, box, params, Q)` 给出电荷、能量、力、∂E/∂box；`coulomb="ewald_reference"` 是稠密参考。`make_energy()` 返回 fn(coords, box, params, Q) → (E, q*, status)，q* 经隐式解，可求 dq*/dR、dq*/dbox 与 HVP（邻居表按当前坐标建好后固定）。
- `polarization.pb_coupling.make_qeq_pb_implicit(...)`：QEq + 线性 PB 的隐式版，能量对坐标任意阶可导（dq*/dR、HVP）。很慢，一个水分子在 33³ 网格上 HVP 要几分钟。
- `make_qeq_pb(m, pb_model, grid, r_max, cfg)`：QEq 加线性 PB 反应场，只支持纯电荷。PB 模型应取 ε_in = 1，否则会重复计数；输出 `consistent_dielectric` 标志。
- 精度见 `experiments/2026-12-05_jaxpbsa3_m11/README.md`。

## 9. 依赖支持矩阵（包版本 1.3.0，2026-12-06 实测）

`pyproject.toml` 的运行时依赖是 `numpy`、`jax`、`scipy`；可选依赖是 `openmm`（在线 MM/PBSA 与 `load_canonical`）、`mdtraj`（轨迹）、`pytest`（测试）。只列实际测过的组合，没有测过的版本不作承诺。

| 组件 | 测过的版本 |
|---|---|
| Python | 3.12.13 |
| jax / jaxlib | 0.10.2 / 0.10.2 |
| numpy | 2.4.6 |
| scipy | 1.18.1 |
| openmm | 8.5.2 |
| mdtraj | 1.11.1 |
| APBS（对照用，不是依赖） | 3.4.1 |

| 设备 | 用途 |
|---|---|
| 181 CPU（`JAX_PLATFORMS=cpu`，fp64） | 全部测试的正确性基线 |
| RTX 2080 Ti（183，驱动 580.196.07） | 冒烟、剖析 |
| RTX 5090（fulda，驱动 615.71.09） | 正式 GPU 基准（§6） |

`import jaxpbsa` 会打开 `jax_enable_x64`（`jaxpbsa/__init__.py`：归约要用 fp64）；fp32 求解由 `Engine(dtype=jnp.float32)` 指定，见 `engine.precision()`。

## 10. 从 2.0 迁移

- **2.0 的 API 和默认值都没有改**：`jaxpbsa.pb`（单态核心、`SolveConfig` 默认仍是 `use_mg=False`）、`jaxpbsa.apbs`（APBS 输入与对拍）、1.0 的在线 MM/PBSA reporter，照原样调用。3.0 期间对 2.0 只改了 `pb/boundary.py` 两处，fp64 取值逐位不变；2.0 全套回归 258 passed（2026-12-06）。
- **3.0 是新增的一层**（`jaxpbsa.engine`、`functional`、`autodiff`、`particle`、`polarization`、`response`、`paths`、`inverse`、`diagnostics`），和 2.0 的差别要注意：
  - 单位：3.0 公开 API 用 nm、e、kJ/mol（§2）；2.0 用 Å、e、kT 或 kcal/mol。
  - 能量：3.0 的 U = ΔJ* − ΔW_out（两态差，含盒外场能修正，§2）；2.0 报的是单态 ½ρᵀu 等 APBS 量。两者差 O(h)，不能逐位对比。
  - 默认求解：3.0 `Engine` 默认 `SolveConfig(tol=1e-8, use_mg=True)`，参考态用 DST；2.0 `SolveConfig` 默认 Jacobi。
  - 表面与电荷映射：3.0 只支持 `spl2`/`spl4`，HVP 要 `spl4` + `spl4`；1.0 在线评分路径用的是原生 binary SES 与三线性映射，没有接入 3.0。
- 从 2.0 的单态结果换到 3.0：用同一组坐标、电荷、半径建 `System.from_angstrom(...)`，用 `pb_model(...)` 写模型，`Engine(...).energy_and_forces(system)`；能量单位 kJ/mol，力 kJ/mol/nm。

## 11. 测试与本机 CI

GitHub 托管 CI 跑不了全套：测试要用没入库的 `data/prepared/`、`experiments/` 下的冻结问题集和本机 APBS 3.4.1。发布前在本机跑 `scripts/ci_local.sh`：2.0 回归（M00 的 27 个文件）+ 3.0 全套 `tests/test_v3_*.py`，串行，输出 JUnit XML 与摘要到 `experiments/<日期>_ci/`。

## 12. 边界、温度、失败状态与回调（第一阶段，2026-12-16）

计划 `docs/superpowers/plans/2026-12-16-phase1-numerical-reliability.md`，记录 `experiments/2026-12-16_phase1/ledger.md`。

**边界。** `pb_model(boundary=...)`：
| 值 | 类型 | 参考态 | 说明 |
|---|---|---|---|
| `sdh` / `mdh` / `dh_netcharge` / `coulomb` / `zero` | 有限盒 Dirichlet | `coulomb`（`zero` 时为 `zero`） | 原有 |
| `periodic` | 周期（L = n·h，节点 0..n−1） | 同边界 | 无盐时奇异：规范 mean(u) = 0；带净电荷时 `background="auto"`（默认，解析为 uniform：均匀中和背景，同 `particle/` 的 Ewald 约定）或 `"none"`（→ `CONSTRAINT_FAILURE`）。有盐时非奇异 |
| `neumann` | 零通量，节点式有限体积 | 同边界 | 边界节点半控制体积、边界平面上的面半面积；`background="auto"` 解析为 none：无盐带净电荷 → `CONSTRAINT_FAILURE`；显式 `background="uniform"` 加均匀中和背景（按控制体积权重，2026-12-16 第二阶段） |

背景只作用于无盐（奇异）态；有盐态由离子中和、不加背景。`model_id` 对周期 / Neumann 含 `bg=`。孤立带电分子的溶剂化仍推荐 `sdh` / `mdh`。周期带电体系的能量含 O(1/L) 有限尺寸项，修正模块计划中（第二阶段 2.5）。

周期 / Neumann 没有盒外场能（ΔW_out ≡ 0），能量 U = ΔJ*。预条件为常系数 FFT 逆（Neumann 为偶延拓）。制造解观测阶：周期 2.02/2.01，Neumann 2.06/2.03；晶格平移能量逐位不变。规范与相容诊断：`PeriodicLowered.diagnostics(f, u)` → `SolveDiagnostics(constraint_violation, gauge_error)`。力、HVP、参数导数（ε_in、ε_out、w、离子半径、T）对中心差分 ≤ 1.5e-6（`tests/test_v3_periodic_derivatives.py`）。

**温度。** `temperature_K`（默认 298.15，逐位不变）。线性 PB 中 l_B 与 kT 的温度依赖相消，T 只经 κ²(T) 进入（无盐 Born 能与 T 无关，实测 7.7e-16）；NPB 的 Boltzmann 项真实依赖 T。`parameter_gradients()["dE_dtemperature"]` 只对线性 PB 给出。NPB 的解析 dE/dT 未做（功能清单保留）。

**状态与失败阶段。** 状态码 0–8：CONVERGED、MAX_ITER、STAGNATED、NONFINITE、LINESEARCH_FAIL、UNSTABLE、BREAKDOWN、INVALID_MODEL、CONSTRAINT_FAILURE（`jaxpbsa.engine.result.STATUS_NAMES`）。`energy_and_forces` / `parameter_gradients` 另返回 `output_finite`、`failure_status`、`failure_stage`（INPUT → FORWARD_SOLVENT → FORWARD_REFERENCE → OUTPUT，取第一个失败）；`grad_valid` = 输入有限 ∧ 两态收敛 ∧ 输出有限。批量（`energy_and_forces_batch`）中坏样本不影响其余样本（实测差 ≤ 5.5e-15）。

**能量的失败语义（第二阶段 T0.1）。** `engine.energy(system)` 在任一态硬失败（NONFINITE、BREAKDOWN、INVALID_MODEL、CONSTRAINT_FAILURE）时值与梯度都为 NaN；MAX_ITER 等仍返回近似值。`engine.energy_report(system)` 给出 `energy`、两态 `status`、`valid`、`failure_status`、`failure_stage`。`energy_grad_report()["adjoint_valid"]` 计入两态前向状态。fp32：周期 / Neumann 可用（对 fp64 能量差 ≤ 2.8e-7），相容阈值 fp32 6.4e-7、fp64 1e-10。

**伴随报告。** `engine.observable_grad(system, obs_fn)`：任意观测量 `obs_fn(u_solvent kT/e, positions Å)` 的值、对坐标梯度（obs 单位/nm）、伴随状态与残差（对隐式 grad 2e-16、对差分 4e-7）。极化：`jaxpbsa.polarization.report.adjoint_report(model, coords, p, Q, obs_fn)`。

**MD 回调失败策略。** `jaxpbsa.md.GuardedEvaluator(fn, policy="hold"|"zero"|"raise", max_force=None)`：失败（求解报无效、值或梯度非有限、超过可选 max_force）时 hold 返回上一次有效值，zero 返回 0，raise 抛异常；计数 `n_calls`、`n_invalid`、`n_held`。CLN025 的 PythonForce 回调可用 `pbcv.pb_compute_guarded`（原 `pb_compute` 不变）。

## 13. 统一公开接口（第二阶段，包版本 1.4.0，2026-12-16）

计划 `docs/superpowers/plans/2026-12-16-phase2-public-interface.md`，记录 `experiments/2026-12-16_phase2/ledger.md`。

**配置与单位。** `Engine` 的 `model`、`grid`、`solver`、`dtype`、`reference_boundary` 只读；改配置用 `eng.replace(model=…, grid=…, …)` 得到新 Engine（lowered 与 jit 缓存全部重建）。`eng.units(method)` / `jaxpbsa.engine.units.OUTPUT_UNITS` 给出每个输出键的单位。所有报告型方法都返回 `valid`、`failure_status`、`failure_stage`（旧键 `grad_valid` 等保留）。`capabilities()` 另含 `boundary`、`background`、`temperature_K` 与 `focus`、`binding`、`pbsa`、`finite_size`、`response`、`charge_optimization`、`parameter_fit`（False，第三阶段）、`openmm`。

| 方法 | 内容 | 单位 |
|---|---|---|
| `eng.focus(system, fine_grid, cutoff_nm=None)` | 两层网格 focusing 的能量与力；**能量定义不同**（分区 ½ρᵀφ，见 `energy_definition`），与 `energy` 不可混用；只支持线性 PB、spl4、298.15 K、参考态 zero/coulomb | kJ/mol、kJ/mol/nm |
| `eng.binding_energy(complex, receptor_idx, ligand_idx, grid_policy=…, ligand_grid=…, receptor_grid=…)` | ΔG_elec = ΔE_Coul(ε_in, R–L) + ΔU_RF（U_C − U_R − U_L），力、dE/dq、dE/dr 对复合物全部原子。`grid_policy`：`shared_cr`（C、R 用本网格，L 用 ligand_grid；论文 Table 8 / run_bd.py 写法）、`shared_all`、`independent` | kJ/mol |
| `eng.binding_placement_report(…, offsets_nm)` | 整体刚体平移各偏移后的 ΔG_elec、均值、标准差（网格放置敏感度） | kJ/mol |
| `Grid.around(positions_nm, spacing_nm, padding_nm)` | 同 `pb.grid.make_grid` 的包围网格 | nm |
| `eng.pbsa(system, gamma_kj_mol_nm2=None, beta_kj_mol=None, sa_w_nm=0.01)` | U + γ·A_smooth + β；平滑 SASA `jaxpbsa.sa.smooth.smooth_sasa`（缺省 γ = Amber INP=1 0.005 kcal/mol/Å²，论文须写明档位） | kJ/mol、nm² |
| `eng.finite_size_report(system)` | 周期带电体系 FS1（立方盒、无盐、均匀背景）：`raw_energy`、`correction`、`corrected_energy`、对电荷与盒长的导数；只去 O(1/L)，不支持组合抛 ValueError；原始能量不变 | kJ/mol |
| `eng.response(system)` | 线性 PB 原子空间响应 K（apply / energy / dense） | kJ/mol/e² |
| `eng.optimize_charges(complex, rec, lig, mu_kj_mol_e2=…, offsets_nm=…, eval_offsets_nm=…)`、`eng.charge_objective(…)` | 配体电荷设计（按组保持净电荷，多放置平均目标，留出放置评价） | kJ/mol |
| `eng.cv_function(system, atom_indices, quantity="energy"/"pbsa")` | MD 集体变量（平移到网格中心，包络力） | kJ/mol、kJ/mol/nm |
| `eng.as_openmm_force(…, expression=None, guard_policy="hold")` | OpenMM PythonForce（给 expression 时为 CustomCVForce，CV 名 s）；失败策略同 §12 | — |
| `eng.export_for_molink(…, out_dir, n_total=…)` | molink 适配器配置（`jaxpbsa.md.molink_adapter:load`）；molink 为可选依赖，`.pjrt` 须在目标 GPU 上编译 | — |
| `eng.energy_report(system)` | 能量与两态状态（§12） | kJ/mol |

**有限尺寸实测**（`tests/test_v3_finite_size.py`，h 0.05 nm、a 0.2 nm 单离子）：原始能量 1/L 斜率对 Wigner 预测 2.0e-4；4 档盒长（1.2–2.4 nm）修正后极差 76.4 → 4.7 kJ/mol（余 O(1/L³) 空腔项）；L 2.4 nm 修正后对 sdh 开放边界 1.6e-3。
