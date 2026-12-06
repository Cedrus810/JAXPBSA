# JAXPBSA 3.0 M03/M04（2026-12-04/05，181 CPU）

计划：`docs/superpowers/plans/2026-12-04-jaxpbsa-3-0-m03-m04.md`。

- `probe_m03_tol.py` / `.json`：测试容差依据（fp64，33³ h=0.5，ion/dipole × LPB/NPB × zero/sdh）
  - ∂J/∂v 与 −c·残差：≤ 2.5e-16
  - 线性零边界 J* 与 ½Σρu·h³：≤ 3.1e-16
  - 非线性零边界 J* 与 APBS `qf − diel − qm`：≤ 1.6e-16
  - 弱场极限 J*_NPB/J*_LPB − 1 对 t 的斜率：2.0014 / 2.0003 / 2.0001
- `probe_field_diff.py` / `.log`：`lower().fields` 在 jit 下与 2.0 `make_force_solver` 构图逐位相同；
  eager 与 jit 相差 1.5e-7（面介电绝对值）/ 2.3e-7（κ̄² 相对），来自 spl4 七次多项式求值的消去噪声
  （同 RESULTS §29 的结论），不是 3.0 构图的差异。
- `pytest_m03_m04.log`：`tests/test_v3_m03_m04.py` + `test_v3_m01_m02.py` 20 passed（77.7 s）
- `pytest_2_0_related.log`：`test_pb_forces` + `test_pb_nonlinear_ions` 33 passed（171.8 s）

操作记录：2026-12-04 第一次运行构图差异探针时，命令开头误带了一个空的 `cat > /tmp/x.py`，
它阻塞在标准输入上，探针本身没有运行，空挂约 4 h 52 min；2026-12-05 停掉后重跑，正常完成。
