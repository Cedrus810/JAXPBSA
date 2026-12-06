"""JAXPBSA 3.0 M07 隐式微分（计划 docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-m07.md）。

容差依据：experiments/2026-12-05_jaxpbsa3_m07/probe_m07.json（181 CPU fp64，33³ h=0.5，dipole，
npb zero 与 lin sdh）：
- 观测量 Σ q_i·B4u(r_i) 的反向梯度 vs 中心差分：R、radii 在 δ=1e-5 处 ≤ 5.5e-8；q 在 δ=1e-4 处 ≤ 5.4e-10。
- 前向 JVP vs 反向梯度点积：相对差 ≤ 8.4e-15。
- 经隐式解求 ΔJ* 全梯度 vs M06 包络力：≤ 8.8e-14（max|F| 5.7）。
- 线性对场梯度 vs 2.0 solve_state_diff：≤ 1.4e-20（相对）。
- 充电积分（NPB 零边界）：Gauss–Legendre 4/6 点与 J* 相对差 6.1e-16 / 1.2e-16。
均取 × 10（实测为 0 或低于 fp64 舍入时取 10·eps）。
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpbsa.autodiff import implicit_solve, make_energy_force
from jaxpbsa.constants import KT_TO_KCAL
from jaxpbsa.functional import Ions, LinearSalt, PBModel, lower, metric_constant
from jaxpbsa.pb.charges import interpolate_bspline
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig, solve_state_diff

TOL_FD_COORD = 6e-7
TOL_FD_Q = 6e-9
TOL_FWD_REV = 1e-13
TOL_VS_ENV = 1e-12          # 相对 max|F|：实测 1.5e-14
TOL_VS_2_0 = 2.2e-15
TOL_CHARGING = 2e-15

G = GridSpec((-8.0, -8.0, -8.0), (33, 33, 33), 0.5)
C = jnp.asarray([[-2.0, 0.13, 0.07], [2.0, -0.11, 0.05]])
Q = jnp.asarray([1.0, -0.6])
R = jnp.asarray([1.8, 1.6])
CFG = SolveConfig(tol=1e-13, max_iter=20000, newton_max_iter=60, newton_inner_tol=1e-3)
MODELS = {"npb_zero": PBModel(eps_in=2.0, electrolyte=Ions((1.0, -1.0), (0.15, 0.15))),
          "lin_sdh": PBModel(eps_in=2.0, electrolyte=LinearSalt(0.15), boundary="sdh")}


def _obs(L):
    def obs(c, q, r):
        u = implicit_solve(L, L.fields(c, q, r), CFG, 1e-13).u
        return jnp.sum(q * interpolate_bspline(u, c, G, 4))
    return obs


@pytest.mark.parametrize("name", list(MODELS))
def test_reverse_gradient_matches_central_difference(name):
    L = lower(MODELS[name], G, 1.8)
    obs = _obs(L)
    obs_j = jax.jit(obs)
    gc, gq, gr = jax.jit(jax.grad(obs, argnums=(0, 1, 2)))(C, Q, R)

    def fd(which, idx, d):
        def at(s):
            return float(obs_j(C.at[idx].add(s) if which == "c" else C,
                               Q.at[idx].add(s) if which == "q" else Q,
                               R.at[idx].add(s) if which == "r" else R))
        return (at(d) - at(-d)) / (2 * d)

    assert abs(fd("c", (0, 0), 1e-5) - float(gc[0, 0])) <= TOL_FD_COORD
    assert abs(fd("c", (1, 1), 1e-5) - float(gc[1, 1])) <= TOL_FD_COORD
    assert abs(fd("r", (1,), 1e-5) - float(gr[1])) <= TOL_FD_COORD
    assert abs(fd("q", (0,), 1e-4) - float(gq[0])) <= TOL_FD_Q


@pytest.mark.parametrize("name", list(MODELS))
def test_forward_mode_matches_reverse_mode(name):
    L = lower(MODELS[name], G, 1.8)
    obs = _obs(L)
    rng = np.random.default_rng(1)
    tc, tq, tr = (jnp.asarray(rng.normal(size=a.shape)) for a in (C, Q, R))
    gc, gq, gr = jax.jit(jax.grad(obs, argnums=(0, 1, 2)))(C, Q, R)
    _, jv = jax.jit(lambda: jax.jvp(obs, (C, Q, R), (tc, tq, tr)))()
    rv = float(jnp.sum(gc * tc) + jnp.sum(gq * tq) + jnp.sum(gr * tr))
    assert abs(float(jv) - rv) / abs(rv) <= TOL_FWD_REV


@pytest.mark.parametrize("name", list(MODELS))
def test_implicit_energy_gradient_equals_envelope_force(name):
    m = MODELS[name]
    rb = "coulomb" if m.boundary == "sdh" else "zero"
    L, Lr = lower(m, G, 1.8), lower(m.reference(rb), G, 1.8)

    def dj(c):
        fs, fr = L.fields(c, Q, R), Lr.fields(c, Q, R)
        dw = L.exterior_energy(c, Q, R) - Lr.exterior_energy(c, Q, R)   # 盒外场能（M05 修订）
        return (L.energy(implicit_solve(L, fs, CFG, 1e-13).u, fs)
                - Lr.energy(implicit_solve(Lr, fr, CFG, 1e-13).u, fr) - dw) * KT_TO_KCAL

    f_imp = -np.asarray(jax.jit(jax.grad(dj))(C))
    f_env = np.asarray(make_energy_force(m, G, 1.8, CFG, rb)(C, Q, R)["force_kcal_mol_A"])
    assert np.abs(f_imp - f_env).max() / np.abs(f_env).max() <= TOL_VS_ENV


def test_linear_field_gradients_match_2_0():
    L = lower(MODELS["lin_sdh"], G, 1.8)
    f = jax.jit(L.fields)(C, Q, R)
    w = jnp.asarray(np.random.default_rng(2).normal(size=G.shape))
    g3 = jax.grad(lambda ff: jnp.sum(w * implicit_solve(L, ff, CFG, 1e-13).u))(f)
    g2 = jax.grad(lambda ff: jnp.sum(w * solve_state_diff(ff, G, CFG).u))(f)
    for k in ("b", "eps_x", "eps_y", "eps_z", "kbar2", "u_bc"):
        a, b = getattr(g3, k), getattr(g2, k)
        assert float(jnp.abs(a - b).max() / jnp.abs(b).max()) <= TOL_VS_2_0, k


def test_nonlinear_charging_integral_equals_stationary_value():
    """J*(1) = ∫₀¹ c·Σ b·u(t b) dt（总稿 §3.3：非线性下 ½q·φ 不是自由能，充电积分是）。"""
    L = lower(MODELS["npb_zero"], G, 1.8)
    f = jax.jit(L.fields)(C, Q, R)
    j1 = float(L.energy(L.solve(f, CFG).u, f))
    x, wt = np.polynomial.legendre.leggauss(6)
    s = sum(0.5 * wi * float(metric_constant(G.h) * jnp.sum(f.b * L.solve(f._replace(b=f.b * 0.5 * (xi + 1)), CFG).u))
            for xi, wi in zip(x, wt))
    assert abs(s - j1) / abs(j1) <= TOL_CHARGING
