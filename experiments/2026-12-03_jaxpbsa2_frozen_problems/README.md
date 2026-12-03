# JAXPBSA 2.0 Phase 4.3 冻结问题集

2026-12-03 · 181 CPU · `scripts/freeze_pb_problems.py`

## 内容

- 19 个 `PBProblem`：
  - ion、dipole、S4 配体：65³ / 97³，ε_in=1/2/4，盐 0/0.15 M，共 18 个。
  - S4 复合物：161×161×193，ε_in=1，盐 0.15 M，1 个。
- 网格 h=0.5 Å；表面 `binary`、`swin=0`。
- 每个 NPZ 存 fp32 的 `b/eps_x/eps_y/eps_z/kbar2/u_bc`，网格元数据，以及 fp64 参考解 `u_ref`。
- 参考解：MG-PCG（dense 粗层尾部），tol=1e-12；全部收敛，relres ≤ 8.7e-13。
- 实际总体积：**439,326,892 bytes（439.3 MB）**，其中 S4 复合物单例 159.8 MB。

机器可读清单：`manifest.json`。NPZ 文件不纳入 commit 草稿；是否保留/删除由用户决定。
