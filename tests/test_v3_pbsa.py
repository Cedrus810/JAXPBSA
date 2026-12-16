"""第二阶段 2.4：平滑 SASA（jaxpbsa/sa/smooth.py）与 Engine.pbsa（2026-12-16，计划
docs/superpowers/plans/2026-12-16-phase2-public-interface.md）。平滑 SASA 的公式来自
experiments/2026-12-12_cln025_pbsa/pbsa_cv.py 的 smooth_area（这里抄一份作参照，避免导入实验脚本的依赖）。"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from jaxpbsa.constants import PROBE_RADIUS
from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.pb.single_state import SolveConfig
from jaxpbsa.sa import GAMMA_INP1, sasa as hard_sasa
from jaxpbsa.sa.jax_sr import golden_spiral

_rng = np.random.default_rng(11)
X = _rng.uniform(-4.0, 4.0, (12, 3))            # Å
RAD = _rng.uniform(1.4, 1.9, 12)
Q = _rng.normal(size=12) * 0.4


def _ref_smooth_area(x, R, u, w):               # pbsa_cv.py smooth_area 原文
    p = x[:, None, :] + R[:, None, None] * u[None, :, :]
    d2 = jnp.sum((p[:, :, None, :] - x[None, None, :, :]) ** 2, axis=-1)
    arg = (R[None, None, :] ** 2 - d2) / (2.0 * R[None, None, :] * w)
    logfree = jax.nn.log_sigmoid(-arg)
    n = x.shape[0]
    logfree = jnp.where(jnp.eye(n, dtype=bool)[:, None, :], 0.0, logfree)
    e = jnp.exp(jnp.sum(logfree, axis=-1))
    return 4.0 * jnp.pi * R ** 2 / u.shape[0] * jnp.sum(e, axis=-1)


def test_smooth_sasa_matches_reference_formula():
    from jaxpbsa.sa.smooth import smooth_sasa
    R = jnp.asarray(RAD + PROBE_RADIUS)
    ref = _ref_smooth_area(jnp.asarray(X), R, jnp.asarray(golden_spiral(960)), 0.1)
    got = smooth_sasa(jnp.asarray(X), jnp.asarray(RAD), w=0.1, per_atom=True)
    assert np.allclose(np.asarray(got), np.asarray(ref), rtol=1e-13, atol=0)


def test_smooth_sasa_tends_to_hard_as_w_shrinks():
    from jaxpbsa.sa.smooth import smooth_sasa
    hard = float(np.sum(np.asarray(hard_sasa(X[None], RAD))))
    rel = [abs(float(smooth_sasa(jnp.asarray(X), jnp.asarray(RAD), w=w)) - hard) / hard for w in (0.3, 0.1, 0.03, 0.01)]
    print("rel diff vs hard", rel)
    # 181 CPU 实测（t4_green.log）：3.4e-2 / 3.3e-3 / 5.2e-4 / 7.8e-4——w ≤ 0.03 Å 后进入 1e-3 量级的采样涨落，
    # 不再单调；所以只要求 0.3 → 0.1 → 0.03 单调下降，w ≤ 0.03 Å 时 ≤ 实测最大 × 10
    assert rel[0] > rel[1] > rel[2]
    assert max(rel[2:]) <= TOL_SMALL_W


TOL_SMALL_W = 7.8e-3


def test_engine_pbsa_consistency_and_fd():
    eng = Engine(pb_model(2.0, salt_molar=0.15, boundary="sdh"), Grid((-0.9, -0.9, -0.9), (37, 37, 37), 0.05), 0.19,
                 SolveConfig(tol=1e-10, max_iter=2000, use_mg=True))
    s = System.create(X / 10, Q, RAD / 10)
    o = eng.pbsa(s)
    pb = eng.energy_and_forces(s)
    gamma = GAMMA_INP1 * 4.184 * 100                               # kJ/mol/nm²
    assert float(o["energy_pb"]) == float(pb["energy"])
    assert float(o["energy_sa"]) == pytest.approx(gamma * float(o["area_nm2"]), rel=1e-14)
    assert float(o["energy"]) == pytest.approx(float(o["energy_pb"]) + float(o["energy_sa"]), rel=1e-14)
    assert np.allclose(np.asarray(o["forces"]), np.asarray(o["forces_pb"] + o["forces_sa"]), rtol=1e-14, atol=1e-12)
    d = np.random.default_rng(12).normal(size=X.shape)
    d /= np.linalg.norm(d)
    st = 1e-5
    ep = float(eng.pbsa(s.replace(positions=s.positions + st * d))["energy_sa"])
    em = float(eng.pbsa(s.replace(positions=s.positions - st * d))["energy_sa"])
    an = float(-jnp.sum(o["forces_sa"] * d))
    err = abs((ep - em) / (2 * st) - an) / abs(an)
    print(f"sa force fd {err:.3e}")
    assert err <= TOL_SA_FD and bool(o["valid"])


TOL_SA_FD = 4.7e-9   # 181 CPU 实测 4.7e-10（步长 1e-5 nm）× 10
