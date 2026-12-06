"""JAXPBSA 3.0 M08 约化 HVP（计划 docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-m08.md）。

容差依据：experiments/2026-12-05_jaxpbsa3_m08/probe_m08.json（181 CPU fp64，33³ h=0.5，dipole）：
- spl4 表面（稳定求值 + log 空间连乘）二阶方向导数 vs 一阶导数中心差分：δ=1e-6 处 1.6e-8（d2 = −108.1；
  过渡带最小表面因子 1.2e-11）。
- HVP vs 包络力的中心差分（lin sdh/coulomb、npb zero）：δ=1e-5 处坐标分量 ≤ 4.1e-7（max|Hc| 43），
  电荷分量 ≤ 3.2e-8。
- 6×6 坐标 Hessian 对称性 ‖H − Hᵀ‖/‖H‖ ≤ 7.4e-14。
- jax.jvp(jax.grad(ΔJ 经 implicit_solve)) 与 HVP ≤ 4.6e-14。
2026-12-05 能量改为 U = ΔJ* − ΔW_out 后重测（probe_m08_wout.json）：4.1e-7 / 3.2e-8 / 7.4e-14 / 4.6e-14，容差不变。
均取 × 10。
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpbsa.autodiff import implicit_solve, make_energy_force, make_hvp
from jaxpbsa.constants import KT_TO_KCAL
from jaxpbsa.functional import Ions, LinearSalt, PBModel, lower
from jaxpbsa.functional.surface import spline_accessibility_stable
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig
from jaxpbsa.pb.surface_spline import spline_offsets

TOL_SURF_D2 = 2e-7
TOL_HVP_FD_COORD = 5e-6
TOL_HVP_FD_Q = 4e-7
TOL_SYM = 8e-13
TOL_FWD_OVER_REV = 5e-13

G = GridSpec((-8.0, -8.0, -8.0), (33, 33, 33), 0.5)
C = jnp.asarray([[-2.0, 0.13, 0.07], [2.0, -0.11, 0.05]])
Q = jnp.asarray([1.0, -0.6])
R = jnp.asarray([1.8, 1.6])
CFG = SolveConfig(tol=1e-13, max_iter=20000, newton_max_iter=60, newton_inner_tol=1e-3)
MODELS = {"lin_sdh_coulomb": (PBModel(eps_in=2.0, electrolyte=LinearSalt(0.15), boundary="sdh"), "coulomb"),
          "npb_zero": (PBModel(eps_in=2.0, electrolyte=Ions((1.0, -1.0), (0.15, 0.15))), "zero")}


def test_spl4_surface_second_derivative():
    off = spline_offsets(1.8, 0.3, 2.0, G.h)
    rng = np.random.default_rng(0)
    w = {k: jnp.asarray(rng.normal(size=s)) for k, s in
         (("s_x", (32, 33, 33)), ("s_y", (33, 32, 33)), ("s_z", (33, 33, 32)), ("access", (33, 33, 33)))}

    def s(c):
        a = spline_accessibility_stable(c, R, G, 0.3, 2.0, 4, off)
        return sum(jnp.sum(w[k] * a[k]) for k in w)

    e = jnp.zeros_like(C).at[0, 0].set(1.0).at[1, 1].set(0.7)
    d2 = float(jnp.sum(jax.jit(lambda c: jax.jvp(jax.grad(s), (c,), (e,))[1])(C) * e))
    g = jax.jit(jax.grad(s))
    d = 1e-6
    fd = float(jnp.sum((g(C + d * e) - g(C - d * e)) * e) / (2 * d))
    assert abs(fd - d2) <= TOL_SURF_D2


@pytest.mark.parametrize("name", list(MODELS))
def test_hvp_matches_force_central_difference(name):
    m, rb = MODELS[name]
    hvp = make_hvp(m, G, 1.8, CFG, rb, 1e-13)
    ef = make_energy_force(m, G, 1.8, CFG, rb)
    tc = jnp.asarray(np.random.default_rng(1).normal(size=C.shape))
    tq = jnp.asarray([0.3, -0.2])
    hc, hq, _ = hvp(C, Q, R, tc, tq, jnp.zeros_like(R))

    def grads(c, q):
        o = ef(c, q, R)
        return -np.asarray(o["force_kcal_mol_A"]), np.asarray(o["dE_dq"])

    d = 1e-5
    (gcp, gqp), (gcm, gqm) = grads(C + d * tc, Q + d * tq), grads(C - d * tc, Q - d * tq)
    assert np.abs((gcp - gcm) / (2 * d) - np.asarray(hc)).max() <= TOL_HVP_FD_COORD
    assert np.abs((gqp - gqm) / (2 * d) - np.asarray(hq)).max() <= TOL_HVP_FD_Q


@pytest.mark.parametrize("name", list(MODELS))
def test_coordinate_hessian_is_symmetric_and_matches_forward_over_reverse(name):
    m, rb = MODELS[name]
    hvp = make_hvp(m, G, 1.8, CFG, rb, 1e-13)
    basis = jnp.eye(6).reshape(6, 2, 3)
    cols = hvp(C, Q, R, basis, jnp.zeros((6, 2)), jnp.zeros((6, 2)))[0]
    h = np.asarray(cols).reshape(6, 6).T
    assert np.linalg.norm(h - h.T) / np.linalg.norm(h) <= TOL_SYM

    ls, lr = lower(m, G, 1.8), lower(m.reference(rb), G, 1.8)

    def dj(c):
        fs, fr = ls.fields(c, Q, R), lr.fields(c, Q, R)
        dw = ls.exterior_energy(c, Q, R) - lr.exterior_energy(c, Q, R)   # 盒外场能（M05 修订）
        return (ls.energy(implicit_solve(ls, fs, CFG, 1e-13).u, fs)
                - lr.energy(implicit_solve(lr, fr, CFG, 1e-13).u, fr) - dw) * KT_TO_KCAL

    t = basis[0] * 0.6 + basis[4] * 0.8
    ref = jax.jit(lambda: jax.jvp(jax.grad(dj), (C,), (t,))[1])()
    hv = hvp(C, Q, R, t, jnp.zeros(2), jnp.zeros(2))[0]
    assert float(jnp.abs(ref - hv).max()) <= TOL_FWD_OVER_REV


def test_hvp_rejected_for_c1_model():
    with pytest.raises(ValueError):
        make_hvp(PBModel(chgm="spl2"), G, 1.8, CFG)
    with pytest.raises(ValueError):
        make_hvp(PBModel(srfm="spl2"), G, 1.8, CFG)
