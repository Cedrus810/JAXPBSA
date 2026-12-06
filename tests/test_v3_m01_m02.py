"""JAXPBSA 3.0 M01/M02（计划 docs/superpowers/plans/2026-12-04-jaxpbsa-3-0-m01-m02.md）。

容差依据：experiments/2026-12-04_jaxpbsa3_m00/probe_m02_tol.py，181 CPU fp64、33³、5 个随机种子：
转置相对误差最大 2.9e-18，grad 一致性相对误差最大 4.2e-16，J* 与 ½c·bᵀu 相对差最大 2.5e-16
（PCG tol 1e-13）。各取实测峰值 × 10（2.0 设计稿 3_9_TO_4 §3.3 的做法）。
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpbsa.constants import KT_TO_KCAL
from jaxpbsa.engine import System, units
from jaxpbsa.functional import DirichletOperator, linear_functional, metric_constant
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.observables import state_energy_volume_kT
from jaxpbsa.pb.operator import interior_mask
from jaxpbsa.pb.single_state import PBProblem, SolveConfig, solve_state

TOL_TRANSPOSE = 3e-17
TOL_GRAD = 5e-15
TOL_ENERGY = 3e-15

GRID = GridSpec((0.0, 0.0, 0.0), (33, 33, 33), 0.5)
MASK = np.asarray(interior_mask(GRID))


def _problem(seed, shell):
    r = np.random.default_rng(seed)
    n = GRID.shape
    ex = r.uniform(1, 80, (n[0] - 1, n[1], n[2]))
    ey = r.uniform(1, 80, (n[0], n[1] - 1, n[2]))
    ez = r.uniform(1, 80, (n[0], n[1], n[2] - 1))
    k2 = r.uniform(0, 1, n)
    b = r.normal(size=n) * MASK
    ubc = r.normal(size=n) * (~MASK) if shell else np.zeros(n)
    return PBProblem(*(jnp.asarray(a, jnp.float64) for a in (b, ex, ey, ez, k2, ubc)))


@pytest.mark.parametrize("seed", [0, 1])
def test_operator_is_symmetric(seed):
    op = DirichletOperator.from_problem(_problem(seed, True), GRID)
    r = np.random.default_rng(100 + seed)
    u, v = (jnp.asarray(r.normal(size=GRID.shape)) for _ in range(2))
    av, au = op.matvec(v), op.matvec(u)
    rel = abs(jnp.vdot(u, av) - jnp.vdot(v, au)) / (jnp.linalg.norm(u) * jnp.linalg.norm(av))
    assert float(rel) <= TOL_TRANSPOSE
    assert np.array_equal(np.asarray(op.rmatvec(v)), np.asarray(av))
    assert op.metadata["symmetric"] and op.metadata["nullspace"] is None


@pytest.mark.parametrize("seed", [0, 1])
def test_functional_gradient_is_residual(seed):
    """∂J/∂v = −c(Au − b) 在内点、0 在壳层（能量是唯一参考定义，总稿 §4.1）。"""
    p = _problem(seed, True)
    op = DirichletOperator.from_problem(p, GRID)
    w = jnp.asarray(np.random.default_rng(200 + seed).normal(size=GRID.shape))
    grad = jax.grad(linear_functional)(w, p, GRID)
    u = jnp.where(MASK, w, p.u_bc)
    ref = -metric_constant(GRID.h) * (op.apply_full(u) - p.b) * MASK
    assert float(jnp.max(jnp.abs(grad - ref)) / jnp.max(jnp.abs(ref))) <= TOL_GRAD
    assert float(jnp.max(jnp.abs(jnp.where(MASK, 0.0, grad)))) == 0.0


def test_stationary_value_equals_two_point_energy_at_zero_shell():
    p = _problem(3, False)
    sol = solve_state(p, GRID, SolveConfig(tol=1e-13, max_iter=20000))
    assert bool(sol.converged)
    j = linear_functional(sol.u, p, GRID)
    half = 0.5 * metric_constant(GRID.h) * jnp.sum(p.b * sol.u)
    assert float(abs(j - half) / abs(half)) <= TOL_ENERGY
    # ½c·bᵀu 与 2.0 的 ½Σρu·h³ 是同一个量（b = 4π l_B ρ）
    rho = p.b * metric_constant(1.0)  # metric_constant(1) = 1/(4π l_B)
    assert np.isclose(float(state_energy_volume_kT(sol.u, rho, GRID)), float(half), rtol=1e-12)


def test_system_pytree_units_and_padding():
    pos_A = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [9.0, 9.0, 9.0]])
    sysm = System.from_angstrom(pos_A, [1.0, -1.0, 0.7], [1.5, 1.7, 2.0],
                                atom_mask=[True, True, False])
    c, q, r = sysm.internal()
    assert np.allclose(np.asarray(c), pos_A)
    assert np.allclose(np.asarray(q), [1.0, -1.0, 0.0])
    assert np.allclose(np.asarray(r), [1.5, 1.7, 0.0])
    # PyTree：jit / vmap / grad 都能穿过
    f = jax.jit(lambda s: jnp.sum(s.internal()[1] * s.internal()[0][:, 0]))
    assert np.isclose(float(f(sysm)), 0.0 * 1 + (-1.0) * 3.0)
    batch = jax.tree_util.tree_map(lambda a: jnp.stack([a, a]), sysm)
    assert jax.vmap(lambda s: jnp.sum(s.internal()[1]))(batch).shape == (2,)
    # 对坐标求导按总稿 §13 的写法：replace(positions=R)（atom_mask 是 bool 叶子，不能整体 grad）
    g = jax.grad(lambda R: jnp.sum(sysm.replace(positions=R).internal()[0] ** 2))(sysm.positions)
    assert np.allclose(np.asarray(g), 2 * 100 * np.asarray(sysm.positions))
    with pytest.raises(ValueError):
        System.create(np.zeros((2, 3)), [1.0], [1.0, 1.0])


def test_units_follow_kt_to_kcal():
    assert np.isclose(units.kt_to_kj_mol(1.0), KT_TO_KCAL * 4.184)
    assert np.isclose(units.force_kcal_A_to_kj_nm(1.0), 41.84)
