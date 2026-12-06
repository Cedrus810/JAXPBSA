# JAXPBSA 3.0 M00 基线

2026-12-04 · 181 · 细化稿 `docs/JAXPBSA_3_0_DESIGN_DETAIL.md` §9 的 M00 交付。用户原话（2026-12-04）："继续干"。

## 1. 冻结对象

- 代码：2026-12-04 工作区上的 2.0 最终状态（`docs/JAXPBSA_2_0_STATE.md` §7：纯 JAX 实现，原生 CUDA 挂起）。commit 草稿 20–24 和 `2026-12-04_gpu_5090_evidence.md` 尚未执行（STATE §7 D.16）。基线对应的是工作区，不是某个 commit；本窗口没有跑 git。
- 3.0 新代码放在 `jaxpbsa/functional/`、`autodiff/`、`engine/`（D4）。下列 2.0 测试是兼容层的回归门槛，3.0 每个里程碑结束时都要重跑。

## 2. 回归测试

```bash
JAX_PLATFORMS=cpu /home/ruigengji/miniforge3/envs/openmm_dev/bin/python -m pytest -p no:cacheprovider -q \
  $(cat experiments/2026-12-04_jaxpbsa3_m00/test_files.txt)
```

- 范围：`tests/test_pb*.py`（17 个文件）+ `tests/test_apbs*.py`（9 个）+ `tests/test_constants.py`，共 27 个文件。
- 结果：**258 passed，0 failed，708.28 s**（181 CPU，单进程）。日志：`experiments/2026-12-04_jaxpbsa3_m00/pytest_2_0_regression.log`。
- 3 条警告：`jax_cuda12_plugin` 版本（CPU 运行，无影响），以及 `test_pb_batch` 两处 fp64→fp32 scatter 的 FutureWarning（现有行为，未改）。

## 3. 数值与性能基线（引用，不重测）

| 项 | 数值 | 来源 |
|---|---|---|
| golden 9 例（`make_frame_solver`/`TripletSolver`） | `tests/data/pb_golden_v01.json`；dense 粗层下见 `experiments/2026-12-03_jaxpbsa2_dense_coarse/golden_dense.json` | `tests/test_pb_golden.py` |
| 冻结问题集 19 例 | `experiments/2026-12-03_jaxpbsa2_frozen_problems/`（439.3 MB，含 fp64 参考解） | 该目录 README |
| APBS 对拍 | 对拍 README §1–§14 及 RESULTS §28–§32 | `experiments/2026-12-01_jaxpbsa2_apbs_compare/README.md` |
| 2080 Ti 整帧 | S4 复合物 MG 48.53 ms | STATE §1（3.10） |
| 5090 整帧 | S4 复合物 10.29 ms（PDE 7.56 ms），S4 配体 h 0.25 18.01 ms，单离子 1.54 ms；S4 复合物峰值显存 366–508 MiB | RESULTS §33 |
| 力 | 2.0 `pb/forces.py`，对拍 APBS calcforce 16 例 | RESULTS §29 |

## 4. 变分驻值 J* 与 ½ρᵀu·h³（细化稿 §2.3 的实测）

脚本：`experiments/2026-12-04_jaxpbsa3_m00/boundary_work.py`（numpy fp64 后处理，不求解）。结果：`boundary_work.json`。

定义（线性，c = h³/(4π l_B,vac)）：J_min = c·[Σ_int b·u − ½ Σ_faces ε (Δu)²/h² − ½ Σ_int κ̄² u²]，只计至少一端是内点的面。J_all 再减去壳层–壳层面上的常数项。冻结问题是 binary 表面、`dh_netcharge` 溶剂边界、单态（溶剂态）。

| 体系 | 净电荷 | 盐 | J_min − ½ρu（kcal/mol） | 相对 |
|---|---|---|---|---|
| ion（ε_in 1/2/4） | +1 | 0 | +0.1103（三种 ε_in 相同） | 2.8e-4 / 5.5e-4 / 1.1e-3 |
| ion | +1 | 0.15 M | +0.0038 | ≤ 3.8e-5 |
| S4 配体（ε_in 1/2/4） | −4 | 0 | +1.177（三种 ε_in 相同） | 1.3e-4 / 2.7e-4 / 5.3e-4 |
| S4 配体 | −4 | 0.15 M | +0.0045–0.0046 | ≤ 2.1e-6 |
| dipole（6 例） | 0 | 0 / 0.15 M | −1.0e-5 至 −2.4e-6 | ≈ −8e-9 |
| S4 复合物 | 0 | 0.15 M | +9.5e-5 | 1.2e-9 |

读法：

- 净电荷为零时 `dh_netcharge` 壳层值为 0，两种定义应相等。实测相对差约 1e-8，来自冻结数组的 fp32 存储：参考解是对 fp64 组装的问题求的，与 fp32 存储的场重算真残差为 1.7e-8–2.7e-8（manifest 里的 ≤ 8.7e-13 是 fp64 场上的值）。g = 0 时 J − ½bᵀu = ½c·uᵀr，与残差成一阶关系，两者量级一致。
- 带净电荷、零盐时差值是边界功：ion +0.11 kcal/mol，S4 配体（−4 e）+1.18 kcal/mol。差值与 ε_in 无关，只取决于壳层电势。0.15 M 盐把它压到 ≤ 0.005 kcal/mol。
- 壳层–壳层面的常数项：零盐时 ≤ 0.007 kcal/mol。
- **没有测**：两态（溶剂 − 参考，参考态用 Coulomb 边界）差分以后边界功剩多少，以及结合能 ΔΔ 中的残留。冻结集只有溶剂态。

**2026-12-05 更正**：本节只测了溶剂态。两态差分时参考态（ε_in、库仑边界）的边界功很大（Born 离子 22.8 kcal/mol），"J* 作主能量"的结论不成立，已改为 U = ΔJ* − ΔW_out，见 `experiments/2026-12-05_jaxpbsa3_m05/README.md`。

~~对 3.0 的含义（细化稿 §2.3 的决定不变）：J* 作主能量。在零盐、带电体系上，它与 2.0 的 ½ρᵀu 单态能量差在 0.1–1.2 kcal/mol 量级，所以 2.0 和论文的数字继续走 ½ρᵀu 兼容观测量，两者不混用。~~
