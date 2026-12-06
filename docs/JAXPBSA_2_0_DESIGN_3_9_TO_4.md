# JAXPBSA 2.0 设计：3.9 批处理、3.10 profiling 与 CUDA、Phase 4

2026-12-02 · 设计稿（Claude 起草，待用户审阅）· 用户原话："然后 你 负责 写 3。8 之后的设计"

本稿细化 `docs/superpowers/plans/2026-12-02-jaxpbsa-2-0-phase3-rest.md` 中 3.9、3.10 与 Phase 4 的设计。3.8（`write atompot`、能量分量、`PRINT`）由另一窗口施工，本稿只写对它的依赖。

## 必读（开工前全部读完）

1. `docs/JAXPBSA_2_0_DESIGN.md`：总设计稿，特别是 §数据流和接口（批处理）、§CUDA 与新求解算法、§导数与原子力、§实施顺序与验收
2. `docs/JAXPBSA_2_0_APBS_FEATURES.md`：附录 §2（求解）、§4（输出与力）、§5（APOLAR）、§8（批次 3/4）
3. `docs/JAXPBSA_2_0_STATE.md`：现状、用户决定、环境注意
4. `docs/superpowers/plans/2026-12-02-jaxpbsa-2-0-phase3-rest.md`：后续施工计划
5. 本文件

## 0. 共同约束（沿用，不再讨论）

- 现有函数、`PBParams` 默认值、离散格式不动；新能力走新函数 / 新模块（用户 2026-12-02 "是的 现有的 不动"）。`make_frame_solver`、`TripletSolver`、在线路径的数值由 `tests/test_pb_golden.py` 锁定，任何改动后都要重跑。
- `KT_TO_KCAL` 保持现状（"先保持现状"）。
- APBS 对拍容差：场最大差/峰值 ≤ 1e-5、APBS 势相对残差 ≤ 1e-5（"可"）。需要逐值比时用 `run_input(..., constants="apbs")`。
- 测试和对拍一次只开一个进程；不跑 git；GPU、长任务、远程任务先给计划表，等"跑"。
- 4090 / 5090 只跑有决策后果的实验，提交前说明"这批结果决定什么"。

## 1. Task 3.9 批处理

### 1.1 目标（总设计 §数据流和接口“批处理”）

先接通现有固定网格的轨迹路径，C/R/L 共用网格与相位；多分子按网格、数据类型和原子容量分组，再按显存分块批量或顺序求解；显式区分 padding 与物理原子，零电荷原子仍参与介电表面；记录编译次数和组内峰值显存后再定批大小。

### 1.2 范围

- **做**：JAX 原生路径（`standalone.solve_potential` 与 `make_frame_solver` 的单态核心），即 binary / fraction / gaussian 表面。
- **不做**：APBS 输入路径的构图（`surface_mol` 是主机端 numpy，没有可批的设备计算）；它可以批的只有求解一步，收益小，等有用例再说。
- 轨迹（同一分子多帧）继续走现有 `solve_trajectory`（`lax.scan` + warm start），不改。

### 1.3 设计

**分组键**：`(grid.shape, grid.h, dtype, 原子容量 N_cap)`。容量取组内最大原子数，向上取到 64 的倍数，减少不同形状的编译次数。

**网格原点不同怎么批**：`GridSpec` 是静态量（原点以 Python float 进闭包），不同分子的原点不同，不能直接 vmap。做法：每个分子仍按自己的坐标用 `make_grid` 定网格（形状相同才进同一组），再把坐标平移 `origin_common − origin_i`。平移量就是两张网格原点之差，每个分子相对自己网格的离散（亚格点相位）完全不变，所以结果与单独求解相同。

**padding**：沿用 `energy._species` 的做法：补出的原子坐标放在 `origin − 1e4 Å`、电荷 0、半径 0，栅格化时不占任何格点；同时返回 `is_physical[N_cap]` 掩码。零电荷的物理原子保留半径，照常参与介电。

**执行**：`jax.vmap` 单态求解函数。注意：`pcg_solve` 的 `while_loop` 在 vmap 下按整批的最大迭代数运行（已收敛的样本被 select 冻结，结果不变，但时间按最慢的样本算）。所以组内再按原子数或上一次的迭代数排序分块，降低浪费；分块大小 `chunk` 默认按显存估算（见 1.5），CPU 上默认 1（顺序）。

**接口**（新增在 `jaxpbsa/pb/batch.py`，不改 `standalone.py` 现有函数）：

```python
@dataclass(frozen=True)
class BatchGroup:
    grid: GridSpec          # 组内共用 (平移后的) 网格
    n_cap: int
    members: tuple[int, ...]  # 输入列表中的下标

def plan_batches(coords_list, h, padding, dtype, cap_multiple=64) -> list[BatchGroup]
def solve_potential_batch(coords_list, q_list, radii_list, h, params, *, padding=20.0,
                          boundary="dh_netcharge", chunk=None) -> list[dict]
    # 每个分子返回与 solve_potential 相同的字典, 另加 "group", "compile_count"
```

**编译计数**：用 jit 函数的 `_cache_size()` 在每组前后取差，写进结果；JAX 版本若不提供则改用 `jax.monitoring` 的编译事件【未核实，开工时先确认 0.10.2 的接口】。

**实施取舍（2026-12-02）**：JAX 0.10.2 的 `_cache_size()` 可用。CPU fp64 实测把坐标平移到公共原点会改变最后几位，批量结果不能与逐个求解逐位相等；因此实现保留静态原点，在同一逻辑组内按原点子组分别编译。不同原点会增加编译次数，但满足本任务的逐位相等判据。入口位于新模块 `jaxpbsa/pb/batch.py`，现有 `standalone.py` 未改。

### 1.4 验证

| 测试 | 判据 | 依据 |
|---|---|---|
| 批量 = 逐个 | CPU fp64，势差 ≤ 1e-7 × 峰值（独立入口壳层按 fp32 计算，2026-12-03 实测更正）、迭代数相同 | vmap 只改变归约的批维布局，不改每个样本的运算序列；若迭代数不同说明 select 冻结或平移有误 |
| 平移不改变离散 | 平移前后势在舍入级一致、迭代数相同 | **更正（2026-12-03）**：原写“平移量是格点间距的整数倍组合”是错的——两张网格原点之差一般不是 h 的整数倍，平移只保证数学等价；实测势差 ≤ 1.2e-16（zero）、1.7e-11（dh_netcharge，壳层按 fp32 计算） |
| padding 不影响介电 | 有无 padding 的面介电逐元素相等 | padding 原子在盒外 |
| 零电荷物理原子参与介电 | 去掉零电荷原子后面介电变化 | 设计要求 |
| 编译次数 | 同组第二次调用编译次数为 0 | 分组键覆盖所有静态量 |

### 1.5 显存估算（只记录，用于选 chunk）

单样本主要数组：节点场 `b, kbar2, u_bc, u, r, z, p, Ap` 约 8 个、面场 3 个，再加 MG 各层约 1.14 倍 → 约 13 × 节点数 × 字节数。S4 C/R 网格 161×161×193 = 5.0 M 节点，fp32 约 260 MB/样本。GPU 上实测峰值后（`jax.devices()[0].memory_stats()`）再定默认 chunk（GPU 可用，见 2.1）。

## 2. Task 3.10 profiling 与第一项 CUDA 算子

### 2.1 GPU 环境

2026-12-02 实测（181）：`openmm_dev` 启动时仍打印 `jax_cuda12_plugin` 0.11.1 与 `jaxlib` 0.10.2 不兼容的警告，但 JAX 后端为 `gpu`、设备 `CudaDevice(id=0)`（2080 Ti），GPU 可用；用户 2026-12-02 原话："这个 没问题。。。 我试验过了"。此前“JAX 只能走 CPU”是 Claude 只看警告、未实测得出的错误结论，已更正。

因此 3.10 直接用 `openmm_dev`（只运行，不改环境）。冒烟在 181 / 183 的 2080 Ti；4090 / 5090 上的正式计时照全局规则先给计划表。

### 2.2 Profiling 设计

扩展 `scripts/profile_stages.py`（只加，不改现有输出）：

- **阶段**：场组装（电荷 / 表面 / 介电面 / κ̄²）、外边界（DH / sdh / mdh）、参考边界（分块库仑）、PDE（溶剂态 PCG 或 MG-PCG）、参考态 DST、能量归约、完整调用。
- **维度**：网格 97³、129³、161×161×193；分子 ion、S4 配体、S4 复合物；精度 fp32 / fp64；预条件 Jacobi / MG。
- **计时口径**：编译、首次调用、设备驻留稳态（5 次中位数，每次 `block_until_ready`）、含主机↔设备传输的整体；峰值显存（`memory_stats()["peak_bytes_in_use"]`）。
- **融合检查**：对占比前三的阶段导出 HLO（`jax.jit(f).lower(...).compile().as_text()`），看 XLA 是否已经融合；已融合良好的阶段不作为 CUDA 候选。
- **输出**：`experiments/<日期>_jaxpbsa2_profile/` 下的表和 HLO 摘要，结论进 RESULTS。

### 2.3 第一项 CUDA 算子的选择规则

按“稳态占比 × 未融合程度”排序，取第一项。候选（总设计 §CUDA）：面通量 stencil + PCG 向量更新的融合、V-cycle 层间数据搬运、表面栅格化、分块库仑边界。现有证据：`multigrid.py` 注释里的 nsys 记录显示 GPU 忙碌率只有 37%，瓶颈是控制流回主机，而不是 kernel 本身——如果新环境上仍是这样，第一项优先考虑“整轮 V-cycle 融合为一个 kernel”或减少 `while_loop` 回主机，而不是单个 stencil。

### 2.4 FFI 接入设计

- **源码位置**：`jaxpbsa/_cuda/`（C++/CUDA + CMake），构建产物放项目目录，运行时用 `jax.ffi.pycapsule` 加 `jax.ffi.register_ffi_target(..., platform="CUDA")` 注册；不安装进任何环境。
- **Python 包装**：与被替换的 JAX 函数同签名（例：`apply_operator_cuda(u, eps_x, eps_y, eps_z, kbar2, h)`），通过 `PBParams` 之外的新开关选择，默认仍走纯 JAX。
- **批处理**：用 `register_ffi_target_as_batch_partitionable` 或 `vmap_method="broadcast_all"`，与 3.9 的 vmap 兼容。
- **微分**：对 `apply_operator`：算子对 u 线性，`custom_jvp` 的切向 = 同一算子作用于切向量，转置 = 自身（对称）。**更正（2026-12-03）**：这条只对 `apply_operator` 成立，不能套用到网格转移——限制 R 与延拓 P 满足 R = Pᵀ/8，都不是自转置，见 §2.5。
- **原语对拍**：判定公式见 §2.5（3）：逐元素 |差| ≤ 2·γₙ·(T|x|)。（2026-12-03 更正：原写“4 ulp × Σ|项|”，已由 §2.5 取代。）
- **端到端**：相同方程、精度、终止判据（真残差）、输出下比较时间、迭代数、收敛与峰值显存；默认执行路径的选择交用户。

### 2.5 网格转移原语：审查后的决定与数值契约（2026-12-03）

依据：用户 2026-12-03 贴来的审查意见（5 条），逐条核对后成立；下面是决定。

> **状态（2026-12-03 门控后）：CUDA 延拓已停止，不实施。** 限制已接近拷贝下限；延拓由纯 JAX 交错拼接改写解决，并已采用到 `jaxpbsa/pb/multigrid.py`。本节 (3)–(5) 的 FFI 契约保留为未来候选方案，当前不实现、不启用。

**(1) 不是“一个 kernel”**：V-cycle 里限制与延拓之间隔着粗层求解，不能合成一个 kernel。原计划做成两个 FFI 原语 `restrict`、`prolong`；之后若要融合，边界是“残差 + 限制”和“延拓 + 细层校正”。分开计时（`experiments/2026-12-03_jaxpbsa2_profile/transfer_split.json`，S4 复合物层级，fp32，2080 Ti）：细层限制 0.20 ms，与同尺寸逐元素拷贝（0.23 ms）相当，已无空间；**细层延拓 1.52 ms，是拷贝的 6.5 倍**，是真正的目标。粗层单独调用都贴着拷贝参照（约 0.13 ms），量到的是主机派发开销，不能据此判断粗层在完整计算图里的耗时。

**(1b) 先试纯 JAX 改写**：现有 `prolong` 用 `.at[::2].set` 散射加 `moveaxis`。不用散射的交错拼接写法（相邻平均后 stack + reshape + concatenate）与现有实现在 fp32/fp64 下**逐位相同**（`prolong_rewrite.json`）。第一次速度对比被别的 GPU 进程干扰，作废。**2026-12-03 GPU 空闲重测**：细层（粗 81×81×97 → 细 161×161×193）fp32：现有 `prolong` 1.34 ms，交错拼接 0.30 ms，同尺寸拷贝 0.24 ms（1.26 倍）；fp64：2.13 / 0.38 / 0.33 ms（1.14 倍）。两写法 fp32/fp64 逐位相同。测时 GPU 空闲（无其他计算进程）。 **门控结论：纯 JAX 改写已接近拷贝速度，停止 CUDA 延拓**；按 §2.3 在采用改写后重新 profiling，再选第一项 CUDA 算子。

**(2) 重复调用**：`multigrid.py:146` 对同一 r 调了两次 `restrict(r)`。新路径显式保存 `rc = restrict(r)` 只调一次；现有 `v_cycle` 不改（纯 JAX 下 XLA 会做公共子表达式消除，数值不受影响）。

**(3) 数值契约**：
- 布局：C 序连续数组 `[..., nx, ny, nz]`，z 最快；前导维全部视为批维。
- 精度：fp32、fp64 各编一个 kernel，各注册一个 FFI target；不混合精度。
- 算式与顺序：与 JAX 实现相同——限制按 x、y、z 三轴依次做 `0.25·a + 0.5·b + 0.25·c`（轴外补零）；延拓按 x、y、z 依次做“偶点直取，奇点 `0.5·(a + b)`”。
- FMA：kernel 用 `--fmad=false` 编译，不做乘加合并；XLA 侧是否合并不受我们控制，所以不要求逐位相等。
- 判定公式（Higham γ_n 界，u = 单位舍入：fp32 为 2⁻²⁴，fp64 为 2⁻⁵³）：逐元素 |T_cuda(x) − T_jax(x)| ≤ 2·γ_n·(T|x|)，其中 T|x| 是同一算子作用于 |x|（权重全为正，所以等于 Σ|项|）。乘 0.25、0.5 在二进制下精确（不考虑下溢），只有加法有舍入：限制每个输出 3 轮、每轮 2 次加法，n = 6；延拓每轮 1 次加法，n = 3。
- 边界掩码：在 kernel 外处理，与现有 `v_cycle` 一致（调用方乘 `mask`）；kernel 只实现 R 和 P 本身。

**(4) 转置与梯度（候选契约，当前不实施）**：R = Pᵀ/8，都不是自转置。两个原语只在 MG 预条件器内部使用；4.1 的伴随用 `custom_linear_solve`，把整个 PCG 求解当黑盒，`transpose_solve = solve`，不对预条件器内部求导。因此若未来实现原语，也**不注册 JVP / 转置规则**，对它们求导直接报错。以后若真需要，再按 R = Pᵀ/8 分别实现。

**(5) 接入范围（候选契约，当前不实施）**：
- 原语与形状无关，所有层通用（最细层收益最大）。
- **实现与启用分开（2026-12-03 审查第 2 轮）**：限制已接近拷贝下限，原计划第一项只实现并启用延拓原语 `prolong_cuda`，限制继续走 JAX，不做 `restrict_cuda`。**2026-12-03 门控后：纯 JAX 改写已接近拷贝速度，`prolong_cuda` 也停止实施。**
- 原计划开关：`multigrid.make_preconditioner(..., prolong="jax")` 新增关键字，取值 `"jax"`（默认，现有行为）/ `"cuda_fine"`（只替换最细层的延拓）/ `"cuda_all"`（所有层）；经 `SolveConfig` 新字段 `mg_prolong`（默认 `"jax"`）传入。**该开关当前不实现。** `PBParams` 不加字段，`make_frame_solver` 默认路径不受影响。
- 批处理（候选）：kernel 把前导维当批维循环（线程网格多一维），FFI 用 `vmap_method="broadcast_all"`，与 3.9 的 vmap 兼容。
- **布局（候选）**：kernel 只接受 C 连续的行主序数组。JAX 不保证传入布局，Python wrapper 在 `ffi_call` 上声明输入输出布局为行主序（`input_layouts` / `output_layouts` 取默认行主序的显式值），让 XLA 在必要时插入转置拷贝；wrapper 同时检查形状与 dtype。
- **流与设备（候选）**：handler 从 FFI 上下文取当前 CUDA stream（`xla::ffi::PlatformStream<cudaStream_t>`），kernel 在该 stream 上异步发射；不调用 `cudaDeviceSynchronize` / `cudaStreamSynchronize`，不切换设备，不自行分配需要同步释放的内存。错误只检查 `cudaGetLastError` 并以 FFI 错误返回。

第二项（粗层尾部合并）的范围等采用纯 JAX 改写后重新 profiling，并用 nsys 或计算图内测量确认粗层真实耗时后再定。

### 2.6 采用纯 JAX 延拓后的重新 profiling 与下一项 CUDA 候选（2026-12-03）

证据：`experiments/2026-12-03_jaxpbsa2_profile_after_prolong/README.md`、`comparison.json`、`vcycle_breakdown.json`、`hlo_attribution.json`、`surface_breakdown.json`。

- S4 复合物完整单帧 64.98→52.66 ms，溶剂态 PDE 48.25→34.30 ms，迭代数 9→9；PDE fusion 320→222。配体完整单帧 82.21→60.49 ms，PDE 30.90→22.35 ms，迭代数 8→8。单离子完整单帧 5.19→4.46 ms，PDE 4.39→3.63 ms，迭代数 6→6。
- V-cycle 3.635→2.383 ms；细层限制+延拓往返 1.318→0.341 ms。细层平滑 2 次为 0.872 ms，仍是最大单项，但细层 `_smooth` 只有 6 个 fusion，已基本融合，按 §2.3 不作为 CUDA 候选。
- 第 1 层以下粗层尾部作为单个 jit 函数实测 0.626 ms，占 V-cycle 26.3%；PDE 的 222 个 fusion 中，粗层 `_smooth` 占 128 个，仅最粗层 6×6×7 就占 98 个。**下一项 CUDA 算子改为粗层 V-cycle 尾部合成一个 kernel**，细层保持纯 JAX。
- 配体构图 27.07 ms：ion dilation 13.23 ms、probe dilation/erosion 5.64/5.72 ms、harmonic smooth 3.75 ms、栅格化 0.22 ms。HLO 中 `dilate` 仅 2 个 fusion，静态偏移链已被 XLA 融合；本轮不把表面 dilation 列为第一项，后续若做需先验证共享内存分块能否降低其 2109 偏移的访存成本。

> **2026-12-04 状态：原生 CUDA 算子整体挂起**（用户 2026-12-04 原话："暂时不做可以挂起来 然后你就可以 定了"）。依据：5090 上 S4 复合物整帧 10.29 ms（MG-PCG 7.56 ms）、配体紧盒 18.01 ms（构图 4.52 ms），RESULTS §33。下列 §2.4–§2.7 的 FFI 契约保留为恢复时的起点。

### 2.7 第二项：粗层 V-cycle 尾部——范围与数值契约（2026-12-03）

用户 2026-12-03 原话："好了我们继续"。按 §2.5 (1b) 的先例，先做纯 JAX 门控，再决定是否写 CUDA。

**(0) 事实**：`v_cycle` 进入第 k ≥ 1 层时初值恒为 0（`jnp.zeros_like(restrict(r))`），此后光滑、残差、限制、延拓、掩码全是线性运算，所以第 k 层以下的尾部 T_k 是该层 RHS 的**线性映射**；边界节点的 RHS 不起作用（`inv_diag`、残差都乘了掩码），输出边界恒为 0。因此 T_k 等价于一个 n_k × n_k 矩阵（n_k = 第 k 层内点数），每次求解的系数固定，可在 PCG 循环外预先算好。

**(1) 门控：纯 JAX 稠密尾部**
- 做法：取最浅的、内点数 n_k ≤ `mg_dense_max_n` 且 k ≥ 1 的层 k；在 `make_preconditioner` 里（PCG 循环外，每次求解一次）把现有 `v_cycle(levels, 0, e_j, level=k)` 对 n_k 个单位向量批量作用（`vmap`），得到矩阵各列；V-cycle 到第 k 层时改为一次矩阵向量乘。映射与现有实现相同，差别只来自舍入（求和次序不同），所以**不要求逐位相等**。
- 矩阵乘必须用 `precision=HIGHEST`：Ampere 及以后的卡（4090/5090）fp32 默认精度可能走 TF32，误差约 1e-3。
- `mg_dense_max_n` 默认 1024：fp32 矩阵 ≤ 4 MB/分子，构造成本是 n_k 次尾部的批量计算。这是显存/构造成本的取舍，不是数值阈值。S4 复合物取第 4 层 11×11×13（内点 891）；S4 配体取 13×9×11（内点 693）；单离子 65³ 取 9³（内点 343）。没有层满足时保持原样（逐次光滑）。
- 开关：`multigrid.make_preconditioner(..., coarse="sweeps"|"dense", dense_max_n=1024)`，经 `SolveConfig.mg_coarse`（默认 `"sweeps"`，现有行为）、`SolveConfig.mg_dense_max_n` 传入。`PBParams`、`make_frame_solver`、`nonlinear.py`、`gauss_selfcorr.py` 不改；默认路径逐位不变。是否改默认交用户。
- 批维：矩阵构造与应用都只用 jnp/vmap，3.9 的 `vmap` 批处理透明适用（每分子一个矩阵）。
- 不求导：同 §2.5 (4)，预条件器内部不注册导数规则；4.1 的伴随把 PCG 当黑盒。
- 判定（全部报告，不设新阈值）：
  - 原语：同一 RHS 下稠密尾部与逐次光滑尾部的差，以及二者各自与 fp64 逐次光滑结果的差（看新路径的舍入是否落在现有 fp32 路径的噪声量级内）。
  - 端到端（S4 复合物、S4 配体、单离子，181 2080 Ti fp32）：迭代数、真残差、收敛、ΔG/能量差、PDE 与完整单帧稳态时间、峰值显存；CPU fp64 golden 在 `mg_coarse="dense"` 下的迭代数与能量差。
  - 门控结论：若粗层尾部时间降到接近其中第 k 层以上部分的成本，停止 CUDA 尾部；否则按 (2) 实施。

**(1b) 门控结果（2026-12-03，`experiments/2026-12-03_jaxpbsa2_dense_coarse/README.md`）**
- 数值：三个体系的迭代数、真残差都相同；ΔG 相对差 ≤ 8e-8。fp32 稠密路径相对 fp64 的误差与逐次光滑同一量级（3.3e-8 vs 2.7e-8）；fp64 下两条路径差 ≤ 4.5e-16。
- PDE 时间（逐次→稠密）：
  - S4 复合物 34.31→33.70 ms；
  - S4 配体 22.41→21.38 ms；
  - 单离子 3.59→2.56 ms。
  
  每次求解构造矩阵要 0.8–2.0 ms，抵掉了大部分收益。
- 门控：S4 复合物第 1 层起的尾部从 0.711 ms 降到 0.420 ms，派发下限参照（拷贝）是 0.114 ms。第 1–3 层还剩约 0.3 ms/V-cycle，没有降到下限附近。若进入 (2)，收益上限约为 S4 复合物 PDE 的 9%（未测）。
- 是否把 dense 设为默认、是否实施 (2)，交用户决定。
- **用户决定（2026-12-03 原话："可以 但是标一下"）**：
  - dense 设为默认：`PBParams.mg_coarse` / `SolveConfig.mg_coarse` = `"dense"`。**标注：默认结果不再与此前逐位相同**；要复现旧结果，设 `"sweeps"`。S4 复合物完整单帧 48.97→48.53 ms。
  - **(2) CUDA 尾部不实施**，保留为候选；理由是收益上限约为 PDE 的 9%（估算，未测）。

**(2) 候选：CUDA 粗层尾部（2026-12-03 用户决定不实施，以下只作记录）**
- 合并范围：第 k 层（同 (1) 的选法，或第 2 层起）到最粗层的整个尾部，一个 FFI 调用；细层、第 1 层仍是纯 JAX。
- 接口边界：替换 `v_cycle(levels, 0, b_k, level=k)`，输入第 k 层 RHS 与第 k 层起各层的系数（eps_x/y/z、κ̄²、inv_diag），输出第 k 层修正；掩码、布局、流、精度、批维、不求导同 §2.5 (3)–(5)。
- 开关：`SolveConfig.mg_coarse="cuda"`，默认仍为 `"sweeps"`。
- 判定：复合运算没有简单的逐元素 γ_n 界，改用 (1) 的原语口径（与 fp64 参考比较，看是否落在现有 fp32 路径噪声内）加端到端口径。

## 3. Phase 4.1 固定离散场上的伴随（隐式微分）

### 3.1 数学

把内点未知量与壳层分开：u = g + v，g 只在壳层非零（Dirichlet 值），v 只在内点非零。内点方程 A_II v = b_I − A_IB g。用 `lax.custom_linear_solve`：

- `matvec(v) = M·A(M·v) + (1 − M)·v`，M 是内点掩码。在全网格上对称正定，壳层上是恒等，正好让 PCG 的全网格写法直接可用。
- `b = M·(b − A g)`。
- 前向与伴随求解都沿用现有 `pcg_solve` 与 Jacobi / MG 预条件，`symmetric=True`、`has_aux=True`。前向 PCG 的相对容差按原方程 `‖b‖` 与修正方程 RHS 范数之比缩放，以保证迭代数和停止口径与 `solve_state` 一致；伴随 RHS 使用常规 `tol`。`custom_linear_solve` 返回的辅助诊断在包装层按原方程真残差重新计算。

对能量 E(u, θ)（θ = 电荷、ε 面、κ̄²、壳层值），伴随场 λ 满足 A λ = ∂E/∂u，dE/dθ = ∂E/∂θ − λᵀ ∂(A u − b)/∂θ。**2026-12-03 已核实**：JAX 0.10.2 的 `custom_linear_solve` 会对 `b` 与 `matvec` 闭包中的 ε、κ̄² 求导；有限差分验证见 §3.3。

### 3.2 接口（新增，不改 `solve_state`）

```python
def solve_state_diff(problem: PBProblem, grid: GridSpec, cfg: SolveConfig,
                     u_init: jnp.ndarray | None = None) -> PBSolution
    # 与 solve_state 同签名; 只支持线性 PCG 路径; 可对 problem 的全部字段求导
```

非线性（Newton）与 DST 路径暂不提供导数（DST 是常系数直解，求导可直接对 DST 再做一次，但没有用例）。预条件器内部不注册导数；`custom_linear_solve` 把 PCG/MG 求解当黑盒，只对 `matvec` 与右端项求导。

### 3.3 验证

| 量 | 判据 |
|---|---|
| dE/dq_i（经 ρ 与插值） | 与 fp64 中心差分一致 |
| dE/dε_face（随机挑 20 个面） | 同上 |
| dE/dκ̄²（随机节点） | 同上 |
| dE/dg（壳层值） | 同上 |

容差依据：中心差分误差 ≈ C δ² + ε_mach |E| / δ。在 δ ∈ {1e-2, 1e-3, 1e-4, 1e-5}（相对）上扫描，取两项平衡处的实测误差 × 10 作判据，写进测试注释。网格 33³，fp64，PCG tol 1e-12（解误差要远小于差分误差）。

**实施与验证（2026-12-03）**：
- 前向入口与 `solve_state` 在 Jacobi、MG `sweeps`、MG `dense` 下迭代数相同，解差 ≤ 7.2e-15（17³ 代表算例）；零 RHS 与暖启动口径一致。
- `tests/test_pb_differentiable.py` 12 passed：q 两原子、20 个随机 ε 面、20 个随机 κ̄² 节点、20 个随机壳层点，以及 MG dense 预条件下的梯度。
- δ 扫描实测绝对误差峰值：q 约 7e-7/1e-6/2e-7/7e-5；ε 面约 3.0e-6/1.1e-6/3.7e-6/4.8e-5；κ̄² 约 6.4e-6/3.6e-5/6.2e-4/8.9e-3；壳层约 1.5e-8/1.5e-7/3.9e-7/6.1e-6。分别取 δ=1e-4、1e-3、1e-2、1e-2，容差取对应峰值 ×10。
- 联合 `test_pb_differentiable`、`test_pb_single_state`、`test_pb_golden`、`test_pb_standalone`、`test_pb`：41 passed。

## 4. Phase 4.2 坐标导数（原子力）

### 4.1 贡献分解

dE/dx_i =（a）插值权重对 x_i 的导数 +（b）电荷分配 ρ(x) +（c）介电与离子可及图 ε(x)、κ̄²(x) +（d）依赖坐标的边界（sdh 的中心与矩、mdh 的逐原子项）+（e）参考态（溶剂化力 = 溶剂态 − 参考态）。

对应 APBS `calcforce comps` 的三项：qf ≈（a）+（b），db ≈（c）的介电部分，ib ≈（c）的离子部分。

### 4.2 光滑性要求与模型范围

- 电荷：spl0 的三线性权重分段线性，导数在格面上跳变 → 力要用 spl2 / spl4（3.7 已实现，C¹ / C³）。spl2 使用体积能 `½Σρu·h³`；spl4 使用与 B-spline 分配互为伴随的 `½Σqᵢ·B₄u(rᵢ)`，避免三线性点能量破坏 C³ 力。
- 表面：二值体素（binary、APBS `srfm mol`）对坐标几乎处处零导数、在格点上跳变 → **不提供坐标力**，调用时报错说明。当前 `gaussian_gap` 的 GCS 表面由二值 `rasterize_spheres` 构成，坐标梯度恒为 0，也不能作为光滑力模型。Phase 4.2 只支持 `gaussian`；APBS `srfm spl2/spl4` 需在 4.4 实现后再做 db/ib 对拍。
- 自项修正：**2026-12-03 验收修复**：`gauss_selfcorr=True`（`PBParams` 默认）时力路径原会把按 spl0 标定、对坐标只连续的自项修正加进 spl2/spl4 能量（单离子 h=0.5 实测能量 −328.50→−1133.12 kcal/mol，跨格子中点 x=0.25 力 +103.2→−104.9 kcal/mol/Å）。改为 `make_force_solver` 拒绝 `gauss_selfcorr=True`，删去力能量中的修正项；新增拒绝测试，`test_pb_forces` 13 passed。
- 实现：新增 `pb/forces.py`，整个链条（构图 → `solve_state_diff` → 两态能量）在 JAX 中，用 `jax.value_and_grad` 求总力；大网格的反向内存暂未引入 `jax.checkpoint`，留待实际显存测量后决定。
- B-spline 节点：`jnp.where`/`abs` 在节点处会自动微分选中错误单侧分支。spl2/spl4 权重已注册与 APBS `dbspline2/dbspline4` 一致的 `custom_jvp`，原语前值不变，节点处配分函数梯度为 0。

### 4.3 验证

- 光滑模型上与 fp64 有限差分一致（δ 扫描同 3.3），算例 ion、dipole、S4 配体。
- 平移不变性诊断：孤立分子的合力在连续极限下为 0；网格会打破平移不变性，只记录 |ΣF| / max|F_i| 随 h 的变化，不设门槛。
- 与 APBS `calcforce comps` 对拍：在 4.4 的 `srfm spl2` 完成之后进行；在此之前只与有限差分比。
- **2026-12-04 完成**：见 RESULTS §29、对拍 README §13（计划 `docs/superpowers/plans/2026-12-03-jaxpbsa-2-0-calcforce.md`）。16 例逐原子 qf/db/ib 在 1e-5 口径内；表面 spl4 的公式层差异来自七次多项式求值噪声。

**实施与验证（2026-12-03）**：
- `tests/test_pb_forces.py` 12 passed：ion/dipole × spl2/spl4、`dh_netcharge`/`mdh`/`sdh` 边界、S4 配体 4 个坐标分量、非光滑表面/非线性/spl0 拒绝路径。代表最大绝对差：ion spl2 3.1e-7、ion spl4 1.2e-8、dipole spl2 2.3e-7、dipole spl4 2.4e-8、S4 配体 1.4e-9 kcal/mol/Å。
- 孤立偶极平移诊断（gaussian + spl2，零边界）：h=1.0/0.5/0.25 Å 的 `|ΣF|/max|F_i|` 为 3.85e-15/9.32e-15/1.51e-14，三个网格都收敛；只记录，不设门槛。
- Gaussian 密度在 3σ 紧凑截断处不连续，有限差分不能跨越截断；S4 配体原子 90 附近存在这种格点，测试取远离截断的原子。
- 联合 `test_pb_forces`、`test_pb_charges_bspline`、`test_pb_differentiable`、`test_pb_single_state`、`test_pb_golden`、`test_pb_standalone`、`test_pb`：67 passed。证据：`experiments/2026-12-03_jaxpbsa2_forces/README.md`。

## 5. Phase 4.3 可替换预条件器

### 5.1 冻结问题集

新增 `scripts/freeze_pb_problems.py`，把 `PBProblem` 的六个数组和网格存成 npz（`experiments/<日期>_frozen_problems/`）。算例：

| 名称 | 网格 | 介电比 | 盐 | 大约体积 |
|---|---|---|---|---|
| ion / dipole | 65³ | 1:78.54、2:78.54、4:78.54 | 0、0.15 M | 每个约 7 MB（fp32） |
| S4 配体 | 97³ | 同上 | 同上 | 约 22 MB |
| S4 复合物 C | 161×161×193 | 1:78.54 | 0.15 M | 159.8 MB（实际） |

实际写盘总量 **439,326,892 bytes（439.3 MB）**，其中 S4 复合物单例 159.8 MB。参考解：fp64 MG-PCG（dense 粗层尾部）tol 1e-12，19 例全部收敛，relres ≤ 8.7e-13。清单见 `experiments/2026-12-03_jaxpbsa2_frozen_problems/manifest.json`。

### 5.2 候选

| 候选 | 设计要点 | 风险 |
|---|---|---|
| Chebyshev 平滑（替换 V-cycle 里的阻尼 Jacobi） | 以 D⁻¹A 的谱界 [λ_max/α, λ_max] 做 k 阶 Chebyshev；λ_max 用 10 步幂迭代估计，乘 1.1 安全系数。对称，CG 仍适用 | 谱界估计不准时收敛变差；每次构图都要重估 |
| DST/FFT 预条件 | 用常系数问题 ε̄ ∇²（ε̄ 取调和平均）+ κ̄̄² 作 M，用 `dst.py` 直解 | 介电跳变 1:80 时谱等价性差，可能不如 MG |
| 依赖算子的插值 MG（de Zeeuw / Alcouffe–Brandt）+ Galerkin 粗算子 | 插值权重由细层面系数决定；粗层用 RᵀAP（27 点） | **2026-12-03 决定不实施**：Chebyshev/DST 均未超过现有 MG，当前证据不支持投入最大的第三项实现 |

### 5.3 评价口径

在同一冻结问题、相同终止判据（真残差 ≤ tol·‖b‖）下比较：迭代数、时间（CPU 与 GPU，GPU 见 2.1）、峰值内存、按介电比与盐分组的失败率、与参考解的误差。验收：解误差相同，且时间或稳健性有可复现的收益（总设计 §实施顺序 阶段 4）。

### 5.4 实施与 CPU 基准（2026-12-03）

- 新增 `pb/preconditioners.py`：10 步幂迭代估计 λmax（1.1 安全系数）、对称 Chebyshev correction/V-cycle、常系数 DST-I 预条件器；`pb/dst.py` 新增 `constant_coefficient_solve`，原 `poisson_solve` 行为不变。新 API 从 `jaxpbsa.pb` 导出，现有 Jacobi/MG 默认路径未改。
- Chebyshev 默认参数由首轮失败的 `degree=2, alpha=4.0` 改为 **`degree=4, alpha=2.5`**；旧配置在两个真实离子算例上 5000 迭代不收敛，结果作废。新配置在 19 个冻结问题上全部收敛。
- 181 CPU、fp32、tol=1e-6、每例 3 次稳态中位数：Jacobi/MG/Chebyshev/DST 均 **0/19 失败**；迭代数分别为 127–301、7–15、5–9、21–56。相对 Jacobi 的稳态几何平均加速分别为 1.00×、**3.71×**、2.83×、0.483×；相对 MG 分别为 0.269×、1.00×、0.763×、0.130×。
- 12 个 65³ ion/dipole 与 6 个 97³ S4 配体上，MG 均为最快。唯一 161×161×193 S4 复合物上 Chebyshev 2.8465 s、MG 3.0499 s（Chebyshev 快 6.7%），但样本仅 1 个且参考解误差更大，不据此改默认。
- 四种方法相对 fp64 参考解的最大 L2 误差为 2.29e-6 / 9.48e-7 / 1.84e-6 / 2.34e-6，最大真残差均 ≤ 1.00e-6；没有观察到某一候选在解误差上的系统性优势。
- **决定**：保留 Chebyshev/DST 为新 API 与对照，不接入默认路径；**不继续实施算子依赖插值 MG**，因为前两个新候选均未超过现有 MG。
- 限制：本轮只有 CPU 时间；CPU JAX 不提供 `peak_bytes_in_use`，`peak_bytes=null`。GPU 时间与峰值显存仍待后续单独测量。最大算例 MG/Chebyshev setup 65.86/20.77 s、首次求解 100.65/103.75 s，冷编译成本不与稳态混用。
- 回归：preconditioners/multigrid/single_state/golden/standalone/PB 共 **50 passed**；收敛测试覆盖 Chebyshev 默认参数后，preconditioners **6 passed**。证据：`experiments/2026-12-03_jaxpbsa2_preconditioners/README.md`、`report.json`、`summary.json`。

## 6. Phase 4.4 附录批次 3/4 的其余功能

每项开工前另写细化计划；下表只给设计要点和依赖。

| 功能 | 设计要点 | 依赖 / 需读源码 | 需要用户决定 |
|---|---|---|---|
| 三轴不等间距 | **挂起，暂不做**（用户 2026-12-02 原话："先挂起来  暂时不做"）。原因：`GridSpec.h` 是标量，被 charges / operator / multigrid / dst / surface 广泛使用，做的话要改核心或复制一套 | — | 已决定：挂起 |
| 一般离子组成与 `npbe` | ✅ 2026-12-04：`pb/nonlinear_ions.py`（一般离子 Newton，现有 1:1 sinh 未动），能量按 `Vpmg_energy`；APBS 对拍 8 例在容差内（计划 `docs/superpowers/plans/2026-12-04-jaxpbsa-2-0-npbe.md`，RESULTS §30）；mg-auto、calcforce、calcenergy comps 配 npbe 未做 | `vpmg.c` `Vpmg_qmEnergy`、`Vpmg_dielEnergy`、PMG 非线性项 | 否 |
| 派生场 `lap/edens/ndens/qdens` | ✅ 2026-12-04：`apbs/derived.py`，连同 `smol/sspl/vdw/ivdw`；APBS 对拍 5 例在容差内（计划 `docs/superpowers/plans/2026-12-04-jaxpbsa-2-0-derived-fields.md`，RESULTS §31）。按源码 `lap` 为二阶导平均、`edens` 为 ε\|∇u\|² | `Vpmg_fillArray` 的 VDT_* 分支 | 否 |
| `calcforce total/comps` | ✅ 2026-12-04：`apbs/forces_ref.py` + `make_force_solver(components=True)`，APBS 16 例对拍在容差内；只支持 mg-manual + chgm spl2/spl4（RESULTS §29） | `Vpmg_qfForce`、`Vpmg_dbForce`、`Vpmg_ibForce`、`Vacc_splineAcc*` | 否 |
| `srfm spl2/spl4` | ✅ 2026-12-03：主机端 `apbs/surface_spline.py` 逐行复现 `fillcoCoefSpline`/`fillcoCoefSpline4`，APBS 对拍 8 例在容差内；可微 `pb/surface_spline.py` 接入 `make_force_solver(srfm=)`（计划 `docs/superpowers/plans/2026-12-03-jaxpbsa-2-0-srfm-spline.md`，RESULTS §28） | `vpmg.c` | 否 |
| APOLAR | ✅ 能量部分 2026-12-04：`apbs/apolar.py` + `formats/vparam.py`（`read parm flat`），APBS 对拍 6 例在 12 位打印精度内（计划 `docs/superpowers/plans/2026-12-04-jaxpbsa-2-0-apolar.md`，RESULTS §32）；APOLAR 力 2026-12-04 完成（逐原子 ≤ 1.2e-13 相对峰值） | `vacc.c` `Vacc_totalSAV`、`Vacc_wcaEnergy` | 否 |
| YAML/JSON 输入 | 适配到现有 `ApbsInput`；先确认快照里哪些 schema 真能执行（附录 §1） | `apbs/input_file/` | 否 |
| `mg-para` | 串行模拟分区：`pdime`、`ofrac`、分区能量（与 3.6 的 `partID` 逻辑共用） | `nosh.c`、`Vpmg_setPart` | 否 |
| 其他求解家族（FE、BEM、Geoflow、PB-AM/SAM） | 只做外部运行器接口，不实现数值核心 | — | 有用例时再议 |

## 7. 与 3.8 的接口

- 3.8 的 `calcenergy comps`（逐原子能）和 `PRINT` 组合供 4.2 的溶剂化力检验使用（溶剂态 − 参考态）。
- 3.8 的 `write atompot`（`Vgrid_value` 复现）是 4.2 中“插值项”的一致性参照：同一插值规则下，力的插值项应等于原子势梯度。
- 3.8 若改动 `run.py` 的结果字段，3.9 的批处理结果字典应保持同名字段。

## 8. 顺序与需要用户决定的事

顺序：3.9 → 4.1 → 4.2 → 4.3（CPU 部分已完成）→ 4.4 中不依赖 GPU 的项（派生场、`npbe`、`srfm spl2`）→ 4.3 的 GPU 计时（如用户需要）→ 其余 4.4。4.3 的算子依赖插值 MG 已因前两个候选无收益而决定不实施。

需要用户决定：
1. 4.4 中哪些有实际用例（决定优先级）。

已决定：三轴不等间距挂起，暂不做（用户 2026-12-02 原话："先挂起来  暂时不做"）。

（GPU 环境已由用户 2026-12-02 确认可用，见 2.1。）

## 未确认（Claude 推断）

- ~~JAX 0.10.2 的 `custom_linear_solve` 对 matvec 闭包参数（ε、κ̄²）的求导是否可用~~ **已核实（2026-12-03）**：有限差分验证通过，见 §3.3。
- jit 编译计数的接口（`_cache_size()` 或 `jax.monitoring`）在 0.10.2 上的可用性未核实。
- 3.10 的瓶颈判断（控制流回主机）来自 `multigrid.py` 注释里早先的 nsys 记录，在新环境上需要重测。
- 1.5 的显存估算是按数组个数推的，没有实测。
- ~~冻结问题集的写盘量是估算值~~ **已核实（2026-12-03）**：实际 439,326,892 bytes（439.3 MB），见 §5.1 与冻结问题集 manifest。
