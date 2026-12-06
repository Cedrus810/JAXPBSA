"""JAXPBSA 3.0 M13：连续参数路径与参数反演（计划 docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-m13.md）。

容差依据：experiments/2026-12-05_jaxpbsa3_m13/probe_m13.json（181 CPU fp64，33³ h=0.5，PCG tol 1e-12）：
- 电荷缩放路径 U = λ²U(1)：U、dU、d²U 相对误差 ≤ 3.7e-15。
- 一般路径（lin sdh）vs λ 中心差分，δ=1e-4：dU 4.8e-8，d²U 1.1e-6。
- 能量拟合梯度 vs θ 中心差分 δ=1e-5：电荷 1.7e-7，半径 5.9e-8；力拟合（混合二阶）9.3e-8。
- 合成数据恢复：电荷最大误差 3.4e-15。
均取 × 10。
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import minimize

from jaxpbsa.autodiff import make_implicit_energy
from jaxpbsa.functional import LinearSalt, PBModel
from jaxpbsa.inverse import ChargeParam, RadiusParam, make_energy_fit, make_force_fit, sensitivity_svd
from jaxpbsa.paths import d2F_dlambda2, dF_dlambda, make_path_derivatives, thermodynamic_metric
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig

TOL_SCALING = 4e-14
TOL_PATH_DU = 5e-7
TOL_PATH_D2U = 1.2e-5
TOL_FIT_Q = 2e-6
TOL_FIT_R = 6e-7
TOL_FORCE_FIT = 1e-6
TOL_RECOVERY = 3.4e-14

G = GridSpec((-8., -8., -8.), (33, 33, 33), 0.5)
CFG = SolveConfig(tol=1e-12, max_iter=20000)
C0 = jnp.asarray([[-2.0, 0.13, 0.07], [2.0, -0.11, 0.05]])
Q0 = jnp.asarray([1.0, -0.6])
R0 = jnp.asarray([1.8, 1.6])
LIN = PBModel(eps_in=2.0, electrolyte=LinearSalt(0.15), boundary="sdh")

BASE = np.array([[-1.8, 0.1, 0.0], [0.0, 0.0, 0.2], [1.9, -0.1, 0.0]])
CONFS = [BASE + np.random.default_rng(i).normal(0, 0.3, BASE.shape) for i in range(4)]
RAD = np.array([1.6, 1.5, 1.7])
Q_TRUE = np.array([0.6, -0.9, 0.3])
Q_START = np.array([0.3, -0.5, 0.2])


def test_charge_scaling_path_is_quadratic():
    fn = make_path_derivatives(LIN, G, 1.8, CFG, lambda l: (C0, l * Q0, R0))
    u1 = float(fn(1.0)["U"])
    o = fn(0.7)
    assert abs(float(o["U"]) - 0.49 * u1) / abs(u1) <= TOL_SCALING
    assert abs(float(o["dU"]) - 1.4 * u1) / abs(u1) <= TOL_SCALING
    assert abs(float(o["d2U"]) - 2.0 * u1) / abs(u1) <= TOL_SCALING


def test_general_path_matches_central_difference():
    dc = jnp.asarray([[0.3, -0.2, 0.1], [-0.1, 0.25, -0.15]])
    fn = make_path_derivatives(LIN, G, 1.9, CFG,
                               lambda l: (C0 + l * dc, Q0 * (1 + 0.3 * l ** 2), R0 + 0.1 * jnp.sin(l)))
    lam, d = 0.4, 1e-4
    o, p, m = fn(lam), fn(lam + d), fn(lam - d)
    assert abs((float(p["U"]) - float(m["U"])) / (2 * d) - float(o["dU"])) <= TOL_PATH_DU
    assert abs((float(p["dU"]) - float(m["dU"])) / (2 * d) - float(o["d2U"])) <= TOL_PATH_D2U


def test_ensemble_formulas_follow_definitions():
    rng = np.random.default_rng(0)
    du, d2u, beta = rng.normal(2.0, 0.5, 1000), rng.normal(-1.0, 0.2, 1000), 1.7
    assert dF_dlambda(du) == float(np.mean(du))
    assert d2F_dlambda2(du, d2u, beta) == float(np.mean(d2u) - beta * np.var(du))
    g = thermodynamic_metric(np.stack([du, d2u], 1), beta)
    assert np.allclose(g, beta ** 2 * np.cov(np.stack([du, d2u]), bias=True), rtol=1e-12, atol=0)


def test_charge_param_preserves_group_totals():
    qp = ChargeParam([0.3, -0.5, 0.2, 0.4, -0.1], groups=[0, 0, 0, 1, 1])
    q = qp(jnp.asarray(np.random.default_rng(1).normal(size=qp.n_params)))
    assert abs(float(q[:3].sum()) - 0.0) < 1e-14 and abs(float(q[3:].sum()) - 0.3) < 1e-14
    assert np.allclose(np.asarray(qp(qp.theta_of(q))), np.asarray(q), atol=1e-14)
    rp = RadiusParam(0.5)
    assert np.allclose(np.asarray(rp(rp.theta_of(jnp.asarray(RAD)))), RAD, atol=1e-13)


@pytest.fixture(scope="module")
def u_ref():
    e = make_implicit_energy(LIN, G, 1.7, CFG)
    return [float(e(jnp.asarray(c), jnp.asarray(Q_TRUE), jnp.asarray(RAD))) for c in CONFS]


def test_energy_fit_gradients(u_ref):
    qp, rp = ChargeParam(Q_START), RadiusParam(0.5)
    th, d = jnp.asarray([0.05, -0.02]), 1e-5
    fit = make_energy_fit(LIN, G, 1.7, CFG, CONFS, u_ref, qp, radii_fixed=RAD)
    _, gq, _, aux = fit(th)
    assert aux["grad_valid"]
    e = jnp.eye(2) * d
    num = np.array([(fit(th + e[i])[0] - fit(th - e[i])[0]) / (2 * d) for i in range(2)])
    assert np.abs(num - np.asarray(gq)).max() <= TOL_FIT_Q
    fit_r = make_energy_fit(LIN, G, 1.9, CFG, CONFS, u_ref, qp, rparam=rp)
    tr = rp.theta_of(jnp.asarray(RAD * 1.05))
    _, _, gr, _ = fit_r(th, tr)
    e = jnp.eye(3) * d
    num = np.array([(fit_r(th, tr + e[i])[0] - fit_r(th, tr - e[i])[0]) / (2 * d) for i in range(3)])
    assert np.abs(num - np.asarray(gr)).max() <= TOL_FIT_R


def test_force_fit_mixed_second_derivative():
    qp = ChargeParam(Q_START)
    e_true = make_implicit_energy(LIN, G, 1.7, CFG)
    f_ref = [np.asarray(-jax.grad(e_true)(jnp.asarray(c), jnp.asarray(Q_TRUE), jnp.asarray(RAD))) for c in CONFS[:2]]
    ff = make_force_fit(LIN, G, 1.7, CFG, CONFS[:2], f_ref, qp, RAD)
    th, d = jnp.asarray([0.05, -0.02]), 1e-5
    _, g = ff(th)
    e = jnp.eye(2) * d
    num = np.array([(float(ff(th + e[i])[0]) - float(ff(th - e[i])[0])) / (2 * d) for i in range(2)])
    assert np.abs(num - np.asarray(g)).max() <= TOL_FORCE_FIT


def test_synthetic_charge_recovery(u_ref):
    qp = ChargeParam(Q_START)
    fit = make_energy_fit(LIN, G, 1.7, CFG, CONFS, u_ref, qp, radii_fixed=RAD)

    def f_and_g(t):
        loss, g, _, _ = fit(jnp.asarray(t))
        return float(loss), np.asarray(g, float)

    sol = minimize(f_and_g, np.zeros(2), jac=True, method="L-BFGS-B",
                   options={"gtol": 1e-12, "ftol": 1e-20, "maxiter": 200})
    q_fit = np.asarray(qp(jnp.asarray(sol.x)))
    assert np.abs(q_fit - Q_TRUE).max() <= TOL_RECOVERY
    e = make_implicit_energy(LIN, G, 1.7, CFG)
    s, _ = sensitivity_svd(lambda t: jnp.stack([e(jnp.asarray(c), qp(t), jnp.asarray(RAD)) for c in CONFS]), sol.x)
    assert s.min() > 0
