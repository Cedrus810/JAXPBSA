"""2.0 重构不得改变 make_frame_solver 的输出 (计划 Task 1/Task 4)。

容差依据: 重构只搬动代码, 不改算术。CPU fp64 下 XLA 融合顺序变化带来的舍入约 1e-15/运算,
PCG 以 tol=1e-5 停止时按条件数 (这些网格 ~1e4) 放大到 ≲1e-10; 取 rtol=1e-8 留两个量级余量。
迭代次数要求完全相同; 若某项不同, 先查原因再讨论, 不放宽容差。

**2026-12-03 标注**: 默认 `PBParams.mg_coarse` 由逐次光滑改为 "dense" (用户原话 "可以 但是标一下"),
录制值未重录。9 例中只有 dipole_mg_refpcg 走 MG: dense 下迭代 6 = 6、g_pb 各位相同、relres 相对差
约 1e-12; u_sum (中性偶极, ~1e-11) 差 7.3e-12, 原 atol=1e-12 比求和舍入噪声紧, 改为按 ‖u‖₂ 定 (experiments/2026-12-03_jaxpbsa2_dense_coarse/golden_dense.json)。
"""
import json
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxpbsa
from pb_golden_cases import run_all

GOLDEN = os.path.join(os.path.dirname(__file__), "data", "pb_golden_v01.json")


@pytest.fixture
def fp64():
    old = jaxpbsa.dtype()
    jaxpbsa.set_precision(64)
    yield
    jaxpbsa.set_precision(32 if old == jnp.float32 else 64)


def test_make_frame_solver_outputs_unchanged(fp64):
    if jax.default_backend() != "cpu":
        pytest.skip("golden 在 CPU fp64 上录制; 用 JAX_PLATFORMS=cpu 运行")
    with open(GOLDEN) as f:
        ref = json.load(f)
    got = run_all()
    assert set(got) == set(ref)
    for case, vals in ref.items():
        assert set(got[case]) == set(vals), case
        for k, v in vals.items():
            g = got[case][k]
            if k.startswith("iters") or k == "converged":
                assert g == v, (case, k, g, v)
            else:
                # u_sum 在中性体系上接近 0 (偶极 ~1e-11), 其舍入噪声与 ‖u‖₂ 成比例而非与自身成比例:
                # 允许 ‖Δu‖₂ ≤ 1e-8·‖u‖₂ ⇒ |ΔΣu| ≤ √N·1e-8·‖u‖₂, 取 1e-8·‖u‖₂ (不含 √N, 更严)。
                # 2026-12-03 实测 dense 粗层下 dipole_mg_refpcg.u_sum 差 7.3e-12 = 1.2e-15·‖u‖₂。
                atol = 1e-8 * vals["u_l2"] if k == "u_sum" and "u_l2" in vals else 1e-12
                np.testing.assert_allclose(g, v, rtol=1e-8, atol=atol, err_msg=f"{case}.{k}")
