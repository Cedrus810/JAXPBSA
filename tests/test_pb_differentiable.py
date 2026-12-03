import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpbsa.pb.charges import assign_density, source_term
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.observables import (dielectric_energy_kT, mobile_energy_kT,
                                    state_energy_kT)
from jaxpbsa.pb.operator import coulomb_boundary_values, shell_indices
from jaxpbsa.pb.single_state import (PBProblem, SolveConfig, solve_state,
                                     solve_state_diff)

F64 = jnp.float64
CFG = SolveConfig(method="pcg", tol=1e-12, max_iter=5000)


def _grid(n=33, h=0.5):
    return GridSpec(origin=(-0.5 * (n - 1) * h,) * 3, shape=(n, n, n), h=h)


def _problem(n=33):
    grid = _grid(n)
    coords = jnp.asarray([[0.3, -0.2, 0.1], [-1.7, 0.9, 0.4]], F64)
    q = jnp.asarray([1.0, -0.6], F64)
    b = source_term(assign_density(coords, q, grid), grid)
    shell_xyz, shell_flat = shell_indices(grid)
    ub = coulomb_boundary_values(shell_xyz.astype(F64), coords, q, 2.0)
    u_bc = jnp.zeros(grid.shape, F64).reshape(-1).at[shell_flat].set(ub).reshape(grid.shape)
    full = lambda s: jnp.full(s, 2.0, F64)
    eps_x, eps_y, eps_z = full((n - 1, n, n)), full((n, n - 1, n)), full((n, n, n - 1))
    kbar2 = jnp.full(grid.shape, 0.02, F64)
    return PBProblem(b, eps_x, eps_y, eps_z, kbar2, u_bc), grid, coords, q, shell_flat


def _energy(problem, grid, coords, q):
    u = solve_state_diff(problem, grid, CFG).u
    return (state_energy_kT(u, coords, q, grid)
            + dielectric_energy_kT(u, problem.eps_x, problem.eps_y, problem.eps_z,
                                   grid, zmagic=1.0)
            + mobile_energy_kT(u, problem.kbar2, grid, zmagic=1.0))


def _central(fn, x, index, relative_step):
    """Central difference of ``fn(array)`` with respect to one element."""
    step = relative_step * max(abs(float(x[index])), 1e-2)
    xp = x.at[index].add(step)
    xm = x.at[index].add(-step)
    return float((fn(xp) - fn(xm)) / (2 * step))


def test_forward_matches_solve_state_and_diagnostics():
    problem, grid, _, _, _ = _problem(n=17)
    cfg = SolveConfig(method="pcg", tol=1e-11, max_iter=5000)
    ref = solve_state(problem, grid, cfg)
    got = jax.jit(lambda p: solve_state_diff(p, grid, cfg))(problem)
    assert bool(got.converged)
    assert int(got.iters) == int(ref.iters)
    np.testing.assert_allclose(got.relres, ref.relres, rtol=1e-8, atol=1e-14)
    np.testing.assert_allclose(got.u, ref.u, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("coarse", ["sweeps", "dense"])
def test_forward_matches_solve_state_with_mg(coarse):
    problem, grid, _, _, _ = _problem(n=17)
    cfg = SolveConfig(method="pcg", tol=1e-10, max_iter=5000, use_mg=True, mg_coarse=coarse)
    ref = solve_state(problem, grid, cfg)
    got = solve_state_diff(problem, grid, cfg)
    assert bool(got.converged)
    assert int(got.iters) == int(ref.iters)
    np.testing.assert_allclose(got.u, ref.u, rtol=1e-10, atol=1e-12)


def test_zero_rhs_uses_absolute_tolerance():
    problem, grid, _, _, _ = _problem(n=17)
    problem = problem._replace(b=jnp.zeros_like(problem.b), u_bc=jnp.zeros_like(problem.u_bc))
    cfg = SolveConfig(method="pcg", tol=1e-11, max_iter=5000)
    ref = solve_state(problem, grid, cfg)
    got = solve_state_diff(problem, grid, cfg)
    assert bool(ref.converged) and bool(got.converged)
    assert int(got.iters) == int(ref.iters) == 0
    np.testing.assert_array_equal(got.u, ref.u)


def test_warm_start_needs_no_iterations():
    problem, grid, _, _, _ = _problem(n=17)
    cfg = SolveConfig(method="pcg", tol=1e-11, max_iter=5000)
    ref = solve_state(problem, grid, cfg)
    got = solve_state_diff(problem, grid, cfg, u_init=ref.u)
    assert bool(got.converged)
    assert int(got.iters) == 0
    np.testing.assert_allclose(got.u, ref.u, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("atom", [0, 1])
def test_gradient_charge_matches_central_difference(atom):
    problem, grid, coords, q, shell_flat = _problem()
    u_bc = problem.u_bc

    def energy_for_q(qq):
        b = source_term(assign_density(coords, qq, grid), grid)
        p = problem._replace(b=b, u_bc=u_bc)
        return _energy(p, grid, coords, qq)

    grad = jax.jit(jax.grad(energy_for_q))(q)[atom]
    # δ 扫描 (1e-2,1e-3,1e-4,1e-5) 的绝对误差峰值约为 7e-7/1e-6/
    # 2e-7/7e-5；取平衡点 1e-4，峰值 ×10 作为 atol。
    fd = _central(energy_for_q, q, atom, 1e-4)
    np.testing.assert_allclose(grad, fd, rtol=2e-5, atol=2e-7)


def test_gradient_with_mg_preconditioner_matches_central_difference():
    problem, grid, coords, q, _ = _problem(n=17)
    cfg = SolveConfig(method="pcg", tol=1e-10, max_iter=5000, use_mg=True, mg_coarse="dense")
    u_bc = problem.u_bc

    def energy_for_q(qq):
        b = source_term(assign_density(coords, qq, grid), grid)
        p = problem._replace(b=b, u_bc=u_bc)
        u = solve_state_diff(p, grid, cfg).u
        return (state_energy_kT(u, coords, qq, grid)
                + dielectric_energy_kT(u, p.eps_x, p.eps_y, p.eps_z, grid, zmagic=1.0)
                + mobile_energy_kT(u, p.kbar2, grid, zmagic=1.0))

    grad = jax.jit(jax.grad(energy_for_q))(q)
    for atom in range(2):
        fd = _central(energy_for_q, q, atom, 1e-3)
        np.testing.assert_allclose(grad[atom], fd, rtol=2e-5, atol=2e-5)


def _random_indices(shape, count, seed):
    rng = np.random.default_rng(seed)
    return [tuple(int(v) for v in idx) for idx in rng.integers(0, shape, size=(count, len(shape)))]


def test_gradient_face_dielectric_matches_central_difference():
    problem, grid, coords, q, _ = _problem()

    def energy_for_eps(eps_x):
        return _energy(problem._replace(eps_x=eps_x), grid, coords, q)

    grad = jax.jit(jax.grad(energy_for_eps))(problem.eps_x)
    # δ 扫描 (1e-2,1e-3,1e-4,1e-5) 的绝对误差峰值约为 3.0e-6/1.1e-6/
    # 3.7e-6/4.8e-5；取平衡点 1e-3，实测峰值 ×10 作为 atol。
    for index in _random_indices(problem.eps_x.shape, 20, 20261203):
        fd = _central(energy_for_eps, problem.eps_x, index, 1e-3)
        np.testing.assert_allclose(grad[index], fd, rtol=2e-5, atol=2e-6)


def test_gradient_kbar2_matches_central_difference():
    problem, grid, coords, q, _ = _problem()

    def energy_for_kbar2(kbar2):
        return _energy(problem._replace(kbar2=kbar2), grid, coords, q)

    grad = jax.jit(jax.grad(energy_for_kbar2))(problem.kbar2)
    # δ 扫描的绝对误差峰值约为 6.4e-6/3.6e-5/6.2e-4/8.9e-3；
    # 1e-2 处解误差尚未主导，取该点，峰值 ×10 作为 atol。
    for index in _random_indices(problem.kbar2.shape, 20, 20261204):
        fd = _central(energy_for_kbar2, problem.kbar2, index, 1e-2)
        np.testing.assert_allclose(grad[index], fd, rtol=2e-5, atol=7e-5)


def test_gradient_shell_value_matches_central_difference():
    problem, grid, coords, q, shell_flat = _problem()

    def energy_for_shell(u_bc):
        return _energy(problem._replace(u_bc=u_bc), grid, coords, q)

    grad = jax.jit(jax.grad(energy_for_shell))(problem.u_bc)
    # δ 扫描的绝对误差峰值约为 1.5e-8/1.5e-7/3.9e-7/6.1e-6；
    # 取 1e-2，峰值 ×10 作为 atol。
    rng = np.random.default_rng(20261205)
    for flat in rng.choice(np.asarray(shell_flat), size=20, replace=False):
        index = tuple(int(v) for v in jnp.unravel_index(int(flat), grid.shape))
        fd = _central(energy_for_shell, problem.u_bc, index, 1e-2)
        np.testing.assert_allclose(grad[index], fd, rtol=2e-5, atol=2e-7)


def test_diff_rejects_nonlinear_and_dst():
    problem, grid, _, _, _ = _problem(n=9)
    with pytest.raises(ValueError, match="linear"):
        solve_state_diff(problem, grid, SolveConfig(nonlinear=True))
    with pytest.raises(ValueError, match="pcg"):
        solve_state_diff(problem, grid, SolveConfig(method="dst", dst_eps=2.0))
