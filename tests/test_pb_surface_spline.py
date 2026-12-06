"""可微 spline 表面 (pb/surface_spline.py) 与 APBS 主机复现 (apbs/surface_spline.py) 一致。

计划 docs/superpowers/plans/2026-12-03-jaxpbsa-2-0-srfm-spline.md Task B 测试 1。
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxpbsa
from jaxpbsa.apbs.surface_spline import spline4_coeffs, spline_faces_access_apbs
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.surface_spline import spline_accessibility, spline_offsets


@pytest.fixture(autouse=True)
def fp64():
    old = jaxpbsa.dtype()
    jaxpbsa.set_precision(64)
    yield
    jaxpbsa.set_precision(32 if old == jnp.float32 else 64)


def _case():
    g = GridSpec(origin=(-4.0, -4.0, -4.0), shape=(17, 17, 17), h=0.5)
    coords = np.array([[0.13, 0.07, 0.21], [1.37, -0.41, 0.33], [-0.9, 0.8, -0.6],
                       [9.0, 0.0, 0.0], [0.5, 0.5, 0.5], [-3.9, 3.7, -3.95]])
    radii = np.array([1.6, 1.4, 1.2, 1.5, 0.0, 1.1])
    return g, coords, radii


def _bound(order, radii, swin, irad):
    """|JAX − 主机| 的舍入界。spl2: log/exp 连乘, 64ε。spl4: 单项式基求和有抵消, 按
    64ε·Σ_k|c_k|·e^k (最坏原子) 定界; 两边幂次取法也不同 (APBS epsz/kappa 用 d², 这里 d·d)。"""
    eps = np.finfo(float).eps
    if order == 2:
        return 64 * eps
    worst = 0.0
    for R in radii[radii > 0]:
        for rad in (R, R + irad):
            b, e = rad - swin, rad + swin
            c = np.abs(spline4_coeffs(b, e))
            worst = max(worst, float(np.sum(c * e ** np.arange(8))))
    return 64 * eps * worst


@pytest.mark.parametrize("order", [2, 4])
def test_matches_apbs_host_reproduction(order):
    g, coords, radii = _case()
    swin, irad = 0.3, 2.0
    off = spline_offsets(radii.max(), swin, irad, g.h)
    got = spline_accessibility(jnp.asarray(coords), jnp.asarray(radii), g, swin, irad, order, off)
    ex, ey, ez, acc = spline_faces_access_apbs(coords, radii, g, 0.0, 1.0, swin, irad, 0.15, order)
    tol = _bound(order, radii, swin, irad)
    for mine, ref in ((got["s_x"], ex[:-1]), (got["s_y"], ey[:, :-1]), (got["s_z"], ez[:, :, :-1]),
                      (got["access"], acc)):
        mine = np.asarray(mine)
        assert mine.shape == ref.shape
        np.testing.assert_allclose(mine, ref, rtol=0, atol=tol)
        assert np.array_equal(mine == 0.0, ref == 0.0)   # 内核精确为 0, 两边一致
        assert np.array_equal(mine == 1.0, ref == 1.0)


@pytest.mark.parametrize("order", [2, 4])
def test_gradient_is_finite_and_matches_central_difference(order):
    g, coords, radii = _case()
    off = spline_offsets(radii.max(), 0.3, 2.0, g.h)
    w = jnp.asarray(np.random.default_rng(0).normal(size=(16, 17, 17)))

    def f(c):
        return jnp.sum(w * spline_accessibility(c, jnp.asarray(radii), g, 0.3, 2.0, order, off)["s_x"])

    c0 = jnp.asarray(coords)
    grad = np.asarray(jax.grad(f)(c0))
    assert np.all(np.isfinite(grad))
    for idx in [(0, 0), (1, 1), (2, 2)]:
        # δ 扫描 (2026-12-03): spl2 在 1e-5–1e-6 处差 ≤ 6e-9; spl4 单项式基求值噪声 ~4e-10
        # 被 1/δ 放大 (δ=1e-5/1e-6/1e-7 差 3e-5/4e-4/6e-3), 平衡点 δ=1e-4 (差 ≤ 1e-6)
        step = 1e-6 if order == 2 else 1e-4
        cp = np.array(coords); cp[idx] += step
        cm = np.array(coords); cm[idx] -= step
        fd = (float(f(jnp.asarray(cp))) - float(f(jnp.asarray(cm)))) / (2 * step)
        np.testing.assert_allclose(grad[idx], fd, rtol=1e-5, atol=1e-7)
