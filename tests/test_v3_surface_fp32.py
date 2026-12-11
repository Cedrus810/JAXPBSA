"""3.0 spl4 稳定表面在 fp32 下的二阶导（2026-12-06 修复）。

log 空间连乘（_product_map）的二阶导含 ṡ²/s²；面节点落在过渡带最外缘（t ~ 1e-7–1e-5）时，fp32 下
s² 下溢而 ṡ² 不下溢，得 inf/NaN。实测：a6 复合物 h 0.8 Å fp32 HVP 7 个原子行为 NaN；单原子扫描
k = 2–39（×1e-7 Å）修复前全部非有限（experiments/2026-12-06_paper_a6/diag_nan/single_atom_check.log）。
修复：v < √tiny 按 0 计。fp64 的 HVP、力、能量修复前后逐位相同（同目录 hvp_f64_{before,after}.npz）。
"""
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from jaxpbsa.functional.surface import spline_maps_stable  # noqa: E402
from jaxpbsa.pb.grid import GridSpec  # noqa: E402
from jaxpbsa.pb.surface_spline import spline_offsets  # noqa: E402

H, R, W = 0.5, 1.5, 0.3


@pytest.mark.parametrize("k", [2, 10, 39])
def test_fp32_second_derivative_finite_at_band_edge(k):
    g = GridSpec((0.0, 0.0, 0.0), (17, 17, 17), H)
    offs = spline_offsets(R, W, 0.0, H)
    x = np.array([4.25 - (R - W + 2 * W * 1e-8) - k * 1e-7, 4.0, 4.0])  # x 面节点 (4.25, 4, 4) 在过渡带外缘
    f = lambda c: jnp.sum(spline_maps_stable(c[None], jnp.asarray([R], jnp.float32), g, 1.0, 78.54, W, 0.0, 0.0, 4,  # noqa: E731
                                             offs)["eps_x"])
    c = jnp.asarray(x, jnp.float32)
    assert bool(jnp.isfinite(jax.hessian(f)(c)).all())
    assert bool(jnp.isfinite(jax.jvp(jax.grad(f), (c,), (jnp.ones(3, jnp.float32),))[1]).all())
