"""JAXPBSA 3.0 M12 响应算符与低秩近似（计划 docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-m12.md）。

容差依据：experiments/2026-12-05_jaxpbsa3_m12/probe_m12_small.json（181 CPU fp64，33³ h=0.5，12 原子团簇，
PCG tol 1e-11）：½qᵀKq 与直接能量 1.0e-12（相对）；‖K − Kᵀ‖/‖K‖ 1.7e-12；双线性对称 2.8e-12；满秩随机
近似重现 K 1.7e-12。均取 × 10。
计划原写"探针估计随 rank 单调下降"：实测 rank 2→4 估计从 0.54 升到 0.66，不单调，改为不断言；
探针估计（‖(K−QBQᵀ)ω‖/‖Kω‖）与 2-范数不是同一量，不当作上界。
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpbsa.autodiff import make_energy
from jaxpbsa.functional import Ions, LinearSalt, PBModel
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig
from jaxpbsa.response import ResponseOperator, adaptive_lowrank, randomized_lowrank

TOL_U = 1e-11
TOL_SYM = 2e-11
TOL_BILINEAR = 3e-11
TOL_FULLRANK = 2e-11


def _cluster(n=12, seed=0):
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < n:
        p = rng.uniform(-3.5, 3.5, 3)
        if np.linalg.norm(p) < 3.8 and all(np.linalg.norm(p - x) > 1.6 for x in pts):
            pts.append(p)
    return np.array(pts), rng.uniform(1.2, 1.8, n), rng.normal(0, 0.5, n)


G = GridSpec((-8., -8., -8.), (33, 33, 33), 0.5)
CFG = SolveConfig(tol=1e-11, max_iter=20000)
C, R, Q = _cluster()
M = PBModel(eps_in=2.0, electrolyte=LinearSalt(0.15), boundary="sdh")


@pytest.fixture(scope="module")
def op_and_dense():
    op = ResponseOperator(M, G, float(R.max()), C, R, CFG)
    k, ok = op.dense(block=12)
    assert bool(jnp.all(ok))
    return op, np.asarray(k)


def test_quadratic_form_and_symmetry(op_and_dense):
    op, k = op_and_dense
    u = float(make_energy(M, G, float(R.max()), CFG, "coulomb")(jnp.asarray(C), jnp.asarray(Q), jnp.asarray(R)))
    assert abs(0.5 * Q @ k @ Q - u) / abs(u) <= TOL_U
    assert np.linalg.norm(k - k.T) / np.linalg.norm(k) <= TOL_SYM
    rng = np.random.default_rng(5)
    a, b = rng.normal(size=op.n), rng.normal(size=op.n)
    ab, ba = float(op.bilinear(a, b)[0]), float(op.bilinear(b, a)[0])
    assert abs(ab - ba) / abs(ab) <= TOL_BILINEAR


def test_full_rank_reproduces_and_adaptive_stops(op_and_dense):
    op, k = op_and_dense
    ks = 0.5 * (k + k.T)
    lr = randomized_lowrank(op, op.n, oversample=4, key=jax.random.PRNGKey(1))
    assert np.linalg.norm(ks - np.asarray(lr.Q @ lr.B @ lr.Q.T), 2) / np.linalg.norm(ks, 2) <= TOL_FULLRANK
    ad = adaptive_lowrank(op, tol=1e-3, block=4, key=jax.random.PRNGKey(2))
    assert ad.error_estimate <= 1e-3 or ad.Q.shape[1] == op.n
    assert ad.all_valid


def test_geometry_check_and_nonlinear_rejected(op_and_dense):
    op, _ = op_and_dense
    assert op.valid_for(C, R)
    c2 = C.copy()
    c2[3, 1] += 1e-9
    assert not op.valid_for(c2, R)
    with pytest.raises(ValueError):
        ResponseOperator(PBModel(eps_in=2.0, electrolyte=Ions((1.0, -1.0), (0.15, 0.15))), G, 1.8, C, R, CFG)
