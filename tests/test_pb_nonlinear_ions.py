"""一般离子组成的非线性 PB (计划 docs/superpowers/plans/2026-12-04-jaxpbsa-2-0-npbe.md Task D1)。"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxpbsa
from jaxpbsa.constants import BJERRUM_VAC
from jaxpbsa.pb.charges import assign_density, source_term
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.nonlinear import npb_newton
from jaxpbsa.pb.nonlinear_ions import (ion_terms, ion_f, ion_fprime, ion_G, npbe_energy_kT,
                                       npbe_newton_ions)
from jaxpbsa.pb.operator import apply_operator, interior_mask, jacobi_diagonal
from jaxpbsa.pb.solver import pcg_solve


@pytest.fixture(autouse=True)
def fp64():
    old = jaxpbsa.dtype()
    jaxpbsa.set_precision(64)
    yield
    jaxpbsa.set_precision(32 if old == jnp.float32 else 64)


ONE_ONE = ([1.0, -1.0], [0.15, 0.15])
TWO_ONE = ([2.0, -1.0], [0.05, 0.10])   # I = ½(0.05·4 + 0.10·1) = 0.15


def _problem(charge=2.0, n=25, h=0.5, zk=1.27):
    g = GridSpec(origin=(-0.5 * (n - 1) * h,) * 3, shape=(n, n, n), h=h)
    ax = np.asarray(g.origin[0]) + np.arange(n) * h
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    r = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    eps = np.where(r < 2.0, 1.0, 78.54)
    ex = 2 * eps[1:] * eps[:-1] / (eps[1:] + eps[:-1])
    ey = 2 * eps[:, 1:] * eps[:, :-1] / (eps[:, 1:] + eps[:, :-1])
    ez = 2 * eps[:, :, 1:] * eps[:, :, :-1] / (eps[:, :, 1:] + eps[:, :, :-1])
    kbar2 = np.where(r > 4.0, zk, 0.0)
    rho = assign_density(jnp.asarray([[0.13, 0.07, 0.21]]), jnp.asarray([charge]), g)
    b = source_term(rho, g)
    return g, *(jnp.asarray(a) for a in (ex, ey, ez, kbar2)), b, rho


def _lpbe(g, ex, ey, ez, kbar2, b):
    mask = interior_mask(g)
    u, *_ = pcg_solve(lambda v: apply_operator(v, ex, ey, ez, kbar2, g.h), b, jnp.zeros(g.shape),
                      jacobi_diagonal(ex, ey, ez, kbar2, g.h), mask, tol=1e-12, max_iter=20000)
    return u, mask


def test_ion_terms_normalisation_and_neutrality():
    for ions in (ONE_ONE, TWO_ONE):
        q, s = ion_terms(*ions)
        assert float(np.sum(s * q * q)) == pytest.approx(1.0, abs=1e-15)
    q, s = ion_terms(*ONE_ONE)
    np.testing.assert_allclose(s, [0.5, 0.5], atol=1e-15)
    with pytest.raises(ValueError, match="电中性"):
        ion_terms([2.0, -1.0], [0.1, 0.1])


def test_one_one_reduces_to_sinh_and_cosh():
    q, s = ion_terms(*ONE_ONE)
    u = jnp.linspace(-20.0, 20.0, 81)
    np.testing.assert_allclose(ion_f(u, q, s), np.sinh(u), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(ion_fprime(u, q, s), np.cosh(u), rtol=1e-13)
    np.testing.assert_allclose(ion_G(u, q, s), np.cosh(u) - 1.0, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("ions", [ONE_ONE, TWO_ONE])
def test_f_is_derivative_of_G_and_fprime_of_f(ions):
    # 含 |q u| > U 的延拓段: 原函数/导数严格对应 (中心差分 δ=1e-6, 舍入 ~ε|G|/δ)
    q, s = ion_terms(*ions)
    u = jnp.asarray(np.linspace(-40.0, 40.0, 161) + 0.0137)
    d = 1e-6
    fd_f = (ion_G(u + d, q, s) - ion_G(u - d, q, s)) / (2 * d)
    fd_fp = (ion_f(u + d, q, s) - ion_f(u - d, q, s)) / (2 * d)
    np.testing.assert_allclose(fd_f, ion_f(u, q, s), rtol=1e-6)
    np.testing.assert_allclose(fd_fp, ion_fprime(u, q, s), rtol=1e-6)


def test_one_one_newton_matches_existing_sinh_newton():
    g, ex, ey, ez, kbar2, b, _ = _problem()
    u_lin, mask = _lpbe(g, ex, ey, ez, kbar2, b)
    kw = dict(tol=1e-11, inner_tol=1e-3, max_newton=60, max_iter=20000)
    u_old, _, _, ok_old = npb_newton(ex, ey, ez, kbar2, b, u_lin, mask, g.h, use_mg=False, **kw)
    q, s = ion_terms(*ONE_ONE)
    u_new, _, _, ok_new, quq = npbe_newton_ions(ex, ey, ez, kbar2, b, u_lin, mask, g.h, q, s,
                                                use_mg=False, **kw)
    assert bool(ok_old) and bool(ok_new)
    rel = float(jnp.max(jnp.abs(u_new - u_old)) / jnp.max(jnp.abs(u_old)))
    # 2026-12-04 实测 2.6e-19 (同一方程、同一迭代路径); 判据放到 tol 1e-11 的解误差量级
    assert rel < 1e-9


def test_two_one_newton_converges_and_is_not_odd():
    g, ex, ey, ez, kbar2, b, _ = _problem(charge=4.0)
    u_lin, mask = _lpbe(g, ex, ey, ez, kbar2, b)
    q, s = ion_terms(*TWO_ONE)
    kw = dict(tol=1e-11, inner_tol=1e-3, max_newton=60, max_iter=20000, use_mg=False)
    up, _, rp, okp, _ = npbe_newton_ions(ex, ey, ez, kbar2, b, u_lin, mask, g.h, q, s, **kw)
    un, _, rn, okn, _ = npbe_newton_ions(ex, ey, ez, kbar2, -b, -u_lin, mask, g.h, q, s, **kw)
    assert bool(okp) and bool(okn)
    # 2:1 盐的 Boltzmann 项不是奇函数: 正负电荷的解在离子区不互为相反数
    # (全网格峰值在电荷中心, 那里没有离子项, 不能作参照)
    ionr = kbar2 > 0
    asym = float(jnp.max(jnp.where(ionr, jnp.abs(up + un), 0.0)))
    assert asym > 1e-2 * float(jnp.max(jnp.where(ionr, jnp.abs(up), 0.0)))
    # 真残差 (离子项用精确 exp, 离子区 |q u| < U 时与延拓式相同)
    r = (apply_operator(up, ex, ey, ez, jnp.zeros_like(kbar2), g.h)
         + kbar2 * ion_f(up, q, s) - b) * mask
    assert float(jnp.linalg.norm(r)) <= 1e-11 * float(jnp.linalg.norm(b * mask)) * 1.01


def test_weak_field_limit_is_linear():
    g, ex, ey, ez, kbar2, b, _ = _problem(charge=1e-4)
    u_lin, mask = _lpbe(g, ex, ey, ez, kbar2, b)
    q, s = ion_terms(*TWO_ONE)
    u, *_ = npbe_newton_ions(ex, ey, ez, kbar2, b, u_lin, mask, g.h, q, s, tol=1e-12,
                             inner_tol=1e-3, max_newton=60, max_iter=20000, use_mg=False)
    rel = float(jnp.max(jnp.abs(u - u_lin)) / jnp.max(jnp.abs(u_lin)))
    umax_ion = float(jnp.max(jnp.where(kbar2 > 0, jnp.abs(u_lin), 0.0)))
    # 2:1 的二阶项系数 ½Σ s q³ = −½·... 量级 O(u): 相对差应不超过离子区 |u| 的量级
    assert rel < 10 * umax_ion


def test_reports_max_abs_qu_in_ion_region():
    g, ex, ey, ez, kbar2, b, _ = _problem(charge=40.0)
    u_lin, mask = _lpbe(g, ex, ey, ez, kbar2, b)
    q, s = ion_terms(*TWO_ONE)
    u, it, rr, ok, quq = npbe_newton_ions(ex, ey, ez, kbar2, b, u_lin, mask, g.h, q, s, tol=1e-10,
                                          inner_tol=1e-3, max_newton=80, max_iter=20000,
                                          use_mg=False)
    want = float(jnp.max(jnp.where(kbar2 > 0, jnp.max(jnp.abs(q)) * jnp.abs(u), 0.0)))
    assert float(quq) == pytest.approx(want, rel=1e-12)


def test_energy_components_zero_salt_and_small_field():
    g, ex, ey, ez, kbar2, b, rho = _problem(charge=1e-3)
    zmagic = 4 * np.pi * BJERRUM_VAC
    q, s = ion_terms(*ONE_ONE)
    u_lin, mask = _lpbe(g, ex, ey, ez, kbar2, b)
    qf = float(jnp.sum(rho * u_lin) * g.h ** 3)
    # 零盐: total = ½ qf
    e0 = npbe_energy_kT(u_lin, qf, ex, ey, ez, jnp.zeros_like(kbar2), g, zmagic, q, s, zkappa2=0.0)
    assert e0["total"] == pytest.approx(0.5 * qf, rel=1e-15) and e0["qm"] == 0.0
    # 弱场 1:1: qf − diel − qm 与线性能量 ½ qf 之差为 O(u⁴) 级
    e1 = npbe_energy_kT(u_lin, qf, ex, ey, ez, kbar2, g, zmagic, q, s, zkappa2=1.27)
    assert e1["total"] == pytest.approx(0.5 * qf, rel=1e-6)
