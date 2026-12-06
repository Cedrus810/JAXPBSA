# JAXPBSA 3.0 整体收口计划（P0/P1 遗留，不含 GPU）

2026-12-05 · 用户原话："整体继续做一做"。P0（M00–M09）与 P1（M10–M13）已完成；M14–M16 属 P2，不阻塞 3.0.0（总稿 §21）。本轮按总稿的验收条款补齐 CPU 上能完成的缺口。GPU 基准仍要用户给节点并说"跑"（全局规则 §4），不在本轮。

| # | 条款 | 现状 | 本轮做什么 |
|---|---|---|---|
| C1 | §15.3 "运行时必须检测 JAX x64 配置，不能把实际被截断为 FP32 的计算标成 FP64"；Fast32/Mixed | `Engine(dtype=float64)` 在 x64 关闭时会悄悄算 fp32，且不报告 | `Engine.capabilities()["precision"]` 给出请求的/实际的 dtype 与 x64 开关；结果字典带 `dtype`。不拦运行。实测 Fast32（fp32 全路径，tol 1e-5）对 Reference64 的能量/力误差（dipole、S4 配体）。Mixed 视 Fast32 实测再定 |
| C2 | §7.3 "输出 primal/adjoint 残差、梯度有效标志"；§16.2 失败注入 | 切线求解状态不返回；没有失败注入测试 | `make_hvp(..., diagnostics=True)` 额外返回两态切线方程的相对残差 ‖K v̇ + F_f ḟ‖/‖F_f ḟ‖（用 jvp 直接算，不另求解）；`Engine.hvp_report`。失败注入测试：迭代上限、非有限输入 → 状态码与 `grad_valid=False`（Engine 能量/力、HVP、极化求解、PME 溢出标志） |
| C3 | §15.1 批量与 per-sample 状态；能力表 `batched` | False | `Engine.energy_and_forces_batch(system)`（前导批维，vmap）：逐样本能量、力、状态；一个坏样本不影响其他样本的结果与有效标志。能力表 `batched=True` |
| C4 | §13.2 公开单位 nm/kJ/mol（D1）；能力表 `periodic` | M10/M11 只有内部单位（Å/kcal） | `engine/particle.py`：`ParticleEngine`（开放边界/PME，nm、kJ/mol，`capabilities()` 含 periodic）与 `PolarizationEngine`（QEq/偶极，nm、kJ/mol）。只做单位换算与封装，不改内部实现 |
| C5 | §16.1 "应测量 egg-box effect 并随网格细化收敛" | 未测 | 单分子在亚格点平移下的能量/力极差随 h 的变化（只记录） |
| C6 | §20 对应表、能力表、STATE | — | 文档同步 |

验证：新测试 `tests/test_v3_consolidation.py`；3.0 全套同批重跑。容差按实测 × 10。
