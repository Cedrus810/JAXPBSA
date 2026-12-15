# PB-CV 提速：热启动、分段计时、sdh 盒外场能修复、molink JaxForce（2026-12-15）

用户 2026-12-15 原话："前面加速 然后 molink 一点？"（"前面" = 上一条回复里的提速项 A1–A4）。
全部在 183（kasuga02，RTX 2080 Ti）上运行；体系 = CLN025 PBSA CV，设置同 `../2026-12-12_cln025_pbsa/paired.py`
（PB fp32，97³ h 0.5 Å，MG-PCG tol 1e-5，sdh 边界，库仑参考态 DST，包络定理；SA fp32 平滑 SASA w 0.1 Å）。
轨迹 `out/traj_A.npy`：从 `starts/start_1.xml` 起无偏置 2 fs × 300 步，逐步记肽坐标。PID 记录 `pids.txt`。

## 结论

| 项 | 结果 | 去留 |
|---|---|---|
| A1 热启动（上一步电势作 PCG 初值） | 冷启动只有 7–8 次 MG-PCG 迭代；热启动省 1–2 次，每次调用 15.2 → 14.1 ms（stride 1，−7%），每 5 / 10 步一次时 −3.5% | 收益小，不接进库 |
| 分段计时 | PB 全程 14.2 ms：溶剂态求解 6.1，盒外场能值 + 梯度 5.0（sdh 3.5 + 库仑 1.7），固定 u 的场构建梯度 3.0，场构建 1.6，DST 0.8；平滑 SASA fp64 14.1 / fp32 1.59 ms | 找到 sdh 慢点 |
| sdh 盒外场能 | 慢在 2.0 `sdh_boundary_values` 的 `xr @ dip` 与 `einsum("sa,ab,sb->s")` 在 jvp + 反传里被编成低效 dot；拼面无效（3.17 → 2.87 ms）。逐元素乘加后单项 fp32 3.16 → 0.35 ms、fp64 121.8 → 1.57 ms | **已改库**（见下） |
| PB-CV 全程（库改动后） | fp32 14.39 → **11.15 ms**；fp64 213.0 → **37.3 ms**。新旧差：fp32 能量 ≤ 0.0012 kJ/mol、力相对 ≤ 1.4e-6；fp64 能量 4.5e-12 kJ/mol、力相对 2.8e-15（11 帧） | |
| SA 精度 | 正式跑（`paired.py` 的 `pbsa_fp32`）本来就用 fp32；fp32 对 fp64：能量 ≤ 2.5e-6 kJ/mol、梯度相对 ≤ 1.3e-6 | 不用改 |
| A4 / molink | JaxForce 每步 **12.0 ms（14.4 ns/day）** 对 PythonForce + CustomCVForce 21.5 ms（8.05 ns/day），**1.79×**；首次求值 0.06 s 对 23.8 s；起点偏置力相对差 3.9e-6（cos 1 − 8e-12），偏置能 −169.0545 对 −169.0548 kJ/mol | 可用 |

molink 每步 12.0 ms 已接近 JAX 函数单独计时（PB 11.1 + SA 1.6），回调开销基本消失；再提速要砍 PB 本身（MG-PCG 6.1 ms、场构建梯度 3.0 ms）。

## 库改动（`jaxpbsa/functional/lower.py`）

- 新增 `_sdh_multipoles`、`_dip_quad_terms`、`_sdh_fast`；`Lowered.boundary_values` 的 sdh 非 traced 分支由 2.0 `sdh_boundary_values` 改为 `_sdh_fast`（径向因子仍用 2.0 `_multipole_tensor`，只换缩并）；`_sdh_salt`（`with_params` 用）也改用 `_dip_quad_terms`。
- 2.0 的 `pb/boundary.py` 没动（APBS 对拍仍走 2.0）。只影响 3.0 `lower()` 路径（`Engine`、envelope、implicit、focus 等）在 sdh 边界下的舍入。
- 核对：`check_sdh_fast.py`（上表）；3.0 涉及 sdh 的 13 个测试文件在 181 CPU（fp64，`JAX_PLATFORMS=cpu`）上重跑：**89 passed、1 skipped**（跳过的是需 `JAXPBSA_SLOW=1` 的慢测试，同 12-06），54 min，`tests/pytest_sdh_files.log`。含 `test_fields_match_2_0_force_path[sdh-spl2/spl4]`。

## molink 接入（`molink_pbsa.py`、`run_molink.py`、`run_molink_183.sh`）

- 适配器 `molink_pbsa.py`：molink `jax_mlp` 基本形式 `energy(pos_nm, box, g) = lam · (s_PBSA − s_offset)`，力由 molink 导出工具 `value_and_grad` 求（即包络力）。molink 代码没改。
- 导出（181 CPU lowering）：`python -m molink.jaxmlp.export --model molink_pbsa:load --model-config molink_export/config.json --symbols <6249 个元素> --periodic --out molink_export/pbsa`，N = 6249，G = 1，StableHLO 25.9 MB，无 custom_call，lower 6.5 s（`molink_export/export.log`）。
- 183 上 `jaxc` 36 s 编出 `model.pjrt`（meta 补 `arch: sm_75`）；运行环境照 molink `experiments/2026-12-07_h2_force_admission/env.sh`（openmm-kokkos `mb-20261120T163052` 插件、primary-context shim、`2026-12-08_jax_overflow/build/libmolink_jax_mlp.so`、openmm_dev 的 PJRT 插件），环境只读。
- **molink 的 bug（没改，报告给用户）**：`molink/jaxmlp/export.py:284` 基本形式的 `donate = tuple(range(2 + ng, 5 + ng))` 按全局参数个数偏移，但全局参数打包成一个数组只占一个位置；G ≥ 2 时 lowering 报 `donate_argnums=(4, 5, 6), but only accepts 6 positional arguments`。应为 `range(3, 6)`（G > 0）。现有测试只覆盖 G = 1。本适配器因此只用 `lam` 一个全局参数，`s_offset` 是导出常数。
- 限制：`.pjrt` 与 GPU 架构、PJRT 插件版本绑定，换卡（5080/5090/4090）要在该机器上重新 `jaxc`；fulda 要用 conda 编译器编的 jaxc（molink STATE §0）。PBS 节点上的运行环境未验证。python 臂的 `pb_calls` 计数为 0（`pbcv._ACTIVE` 的 log 没被 CustomCVForce 内层调用更新，原因未查；计时不受影响）。
