import jax.numpy as jnp
import numpy as np
import pytest

from jaxpbsa.pb.charges import assign_density, source_term
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.operator import coulomb_boundary_values, interior_mask, shell_indices
from jaxpbsa.pb.single_state import PBProblem, SolveConfig, solve_state

F64 = jnp.float64


def _reference_problem(n=33, h=0.5, eps=2.0):
    grid = GridSpec(origin=(-0.5 * (n - 1) * h,) * 3, shape=(n, n, n), h=h)
    coords = jnp.asarray([[0.3, -0.2, 0.1], [-1.7, 0.9, 0.4]], F64)
    q = jnp.asarray([1.0, -0.6], F64)
    b = source_term(assign_density(coords, q, grid), grid)
    shell_xyz, shell_flat = shell_indices(grid)
    ub = coulomb_boundary_values(shell_xyz.astype(F64), coords, q, eps)
    u_bc = jnp.zeros(grid.shape, F64).reshape(-1).at[shell_flat].set(ub).reshape(grid.shape)
    full = lambda s: jnp.full(s, eps, F64)
    prob = PBProblem(b, full((n - 1, n, n)), full((n, n - 1, n)), full((n, n, n - 1)),
                     jnp.zeros(grid.shape, F64), u_bc)
    return prob, grid


def test_dst_matches_pcg_on_reference_problem():
    """参考态条件 (均匀 ε、κ̄²≡0) 下 DST 直解与 PCG 解同一离散方程。
    容差依据: PCG tol=1e-10 时解误差 ≤ cond·tol, 33³ 拉普拉斯 cond ≈ 4n²/π² ≈ 440 → ~4e-8; 取 1e-6。"""
    prob, grid = _reference_problem()
    u_dst = solve_state(prob, grid, SolveConfig(method="dst", dst_eps=2.0)).u
    sol = solve_state(prob, grid, SolveConfig(method="pcg", tol=1e-10, max_iter=5000))
    assert bool(sol.converged)
    err = float(jnp.max(jnp.abs(u_dst - sol.u)) / jnp.max(jnp.abs(u_dst)))
    assert err < 1e-6, err


def test_shell_values_are_kept_exactly():
    prob, grid = _reference_problem()
    m = interior_mask(grid)
    for cfg in (SolveConfig(method="dst", dst_eps=2.0), SolveConfig(method="pcg", tol=1e-8)):
        u = solve_state(prob, grid, cfg).u
        assert bool(jnp.all(jnp.where(m, True, u == prob.u_bc)))


def test_warm_start_from_solution_needs_no_iterations():
    prob, grid = _reference_problem()
    cfg = SolveConfig(method="pcg", tol=1e-8, max_iter=5000)
    sol = solve_state(prob, grid, cfg)
    again = solve_state(prob, grid, cfg, u_init=sol.u)
    assert int(again.iters) == 0 and bool(again.converged)


def test_shape_mismatch_is_rejected():
    prob, grid = _reference_problem()
    bad = prob._replace(eps_x=prob.eps_x[:-1])
    with pytest.raises(ValueError, match="eps_x"):
        solve_state(bad, grid, SolveConfig())


def test_dst_refuses_nonuniform_request():
    prob, grid = _reference_problem()
    with pytest.raises(ValueError, match="dst"):
        solve_state(prob, grid, SolveConfig(method="dst"))
