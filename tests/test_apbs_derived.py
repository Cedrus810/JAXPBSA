"""APBS 派生场与可及度图 (计划 docs/superpowers/plans/2026-12-04-jaxpbsa-2-0-derived-fields.md)。"""
import numpy as np
import pytest

from jaxpbsa.apbs import derived
from jaxpbsa.pb.grid import GridSpec


def _grid(n=9, h=0.5):
    return GridSpec(origin=(-0.5 * (n - 1) * h,) * 3, shape=(n, n, n), h=h)


def _xyz(g):
    ax = [g.origin[d] + np.arange(g.shape[d]) * g.h for d in range(3)]
    return np.meshgrid(*ax, indexing="ij")


def test_lap_is_mean_of_second_derivatives_and_zero_on_shell():
    g = _grid()
    X, Y, Z = _xyz(g)
    u = 1.5 * X * X - 0.25 * Y * Y + 2.0 * Z * Z + 0.3 * X * Y
    lap = derived.lap_field(u, g)
    want = (3.0 - 0.5 + 4.0) / 3.0          # Vgrid_curvature cflag=1: (u_xx+u_yy+u_zz)/3
    np.testing.assert_allclose(lap[1:-1, 1:-1, 1:-1], want, rtol=1e-12)
    shell = np.ones(g.shape, bool)
    shell[1:-1, 1:-1, 1:-1] = False
    assert np.all(lap[shell] == 0.0)


def test_edens_is_eps_grad_squared_with_one_sided_shell():
    g = _grid()
    X, Y, Z = _xyz(g)
    u = 0.7 * X - 0.2 * Y + 0.4 * Z
    eps = np.full(g.shape, 3.0)
    e = derived.edens_field(u, eps, g)
    # 线性场: 中心差分与单侧差分都精确
    np.testing.assert_allclose(e, 3.0 * (0.49 + 0.04 + 0.16), rtol=1e-12)
    u2 = X * X
    e2 = derived.edens_field(u2, np.ones(g.shape), g)
    i = 0  # x 壳层: 单侧 (u[1]-u[0])/h
    gx = (u2[1, 4, 4] - u2[0, 4, 4]) / g.h
    assert e2[i, 4, 4] == pytest.approx(gx * gx, rel=1e-12)


def test_ion_densities():
    g = _grid()
    u = np.zeros(g.shape)
    access = np.ones(g.shape)
    ions = [(1.0, 0.15, 2.0), (-1.0, 0.15, 2.0)]
    nd, qd = derived.ion_density_fields(u, access, ions, "lpbe")
    assert np.all(nd == 0.30) and np.all(qd == 0.0)
    nd0, qd0 = derived.ion_density_fields(u, access, [], "npbe")
    assert np.all(nd0 == 0.0) and np.all(qd0 == 0.0)
    small = np.full(g.shape, 1e-3)
    n_l, q_l = derived.ion_density_fields(small, access, ions, "lpbe")
    n_n, q_n = derived.ion_density_fields(small, access, ions, "npbe")
    np.testing.assert_allclose(n_n, n_l, atol=1e-9)   # 差 O(u⁴)·c
    np.testing.assert_allclose(q_n, q_l, atol=1e-9)   # 差 O(u³)·c
    acc0 = np.zeros(g.shape)
    nd, qd = derived.ion_density_fields(small, acc0, ions, "npbe")
    assert np.all(nd == 0.0) and np.all(qd == 0.0)


def test_vdw_and_ivdw_use_strict_inequality():
    g = GridSpec(origin=(-2.0, -2.0, -2.0), shape=(9, 9, 9), h=0.5)
    c = np.array([[0.0, 0.0, 0.0]])
    r = np.array([1.0])
    vdw = derived.vdw_acc(c, r, g)
    # 节点 (±1, 0, 0) 恰在 d² = R²: 不满足 d² < R², 可及 (=1)
    assert vdw[6, 4, 4] == 1.0 and vdw[2, 4, 4] == 1.0 and vdw[5, 4, 4] == 0.0
    iv = derived.ivdw_acc(c, r, g, 0.5)
    assert iv[7, 4, 4] == 1.0 and iv[6, 4, 4] == 0.0


def test_mol_acc_inside_vdw_zero_outside_inflated_one_and_crevice():
    g = GridSpec(origin=(-4.0, -4.0, -4.0), shape=(17, 17, 17), h=0.5)
    c = np.array([[-1.2, 0.0, 0.0], [1.2, 0.0, 0.0]])
    r = np.array([1.5, 1.5])
    m = derived.mol_acc(c, r, g, srad=1.4, sdens=10.0, irad=0.0)
    vdw = derived.vdw_acc(c, r, g)
    iv = derived.ivdw_acc(c, r, g, 1.4)
    assert np.all(m[vdw == 0.0] == 0.0)
    assert np.all(m[iv == 1.0] == 1.0)
    # 两原子之间腰部 (0, 1.0, 0): vdW 外 (d = 1.562 > 1.5)、膨胀球内; 探针中心须距两原子 ≥ 2.9,
    # 最近只能在 (0, 2.64, 0), 离该点 1.64 > 1.4 → 探针够不到, 属分子内部 (0)
    assert m[8, 10, 8] == 0.0


def test_spline_acc_matches_single_atom_profile():
    g = GridSpec(origin=(-4.0, -4.0, -4.0), shape=(17, 17, 17), h=0.5)
    c = np.array([[0.0, 0.0, 0.0]])
    R, w = 1.75, 0.3
    s = derived.spline_acc(c, np.array([R]), g, w)
    assert s[8, 8, 8] == 0.0 and s[8 + 5, 8, 8] == 1.0          # d = 0, d = 2.5 > R+w
    # d = 1.5 (节点 i=11): sm = d − R + w = 0.05
    sm = 1.5 - R + w
    assert s[11, 8, 8] == pytest.approx(0.75 * sm * sm / w ** 2 - 0.25 * sm ** 3 / w ** 3, rel=1e-14)
