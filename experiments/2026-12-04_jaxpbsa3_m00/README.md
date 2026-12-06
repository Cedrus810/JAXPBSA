# JAXPBSA 3.0 M00（2026-12-04，181 CPU）

总结见 `docs/JAXPBSA_3_0_M00_BASELINE.md`。

- `test_files.txt`：2.0 回归测试文件清单（27 个）
- `pytest_2_0_regression.log`：258 passed，708.28 s
- `boundary_work.py` / `boundary_work.json`：冻结问题集 19 例上 J* 与 ½ρᵀu·h³ 的差
- `probe_m02_tol.py`：M01/M02 测试容差依据（输出见 `tests/test_v3_m01_m02.py` 文首注释）
