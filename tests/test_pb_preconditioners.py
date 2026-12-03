import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.multigrid import build_levels
from jaxpbsa.pb.operator import apply_operator
from jaxpbsa.pb.preconditioners import (chebyshev_correction, estimate_lmax,
                                        make_chebyshev_preconditioner,
                                        make_dst_preconditioner)
from jaxpbsa.pb.single_state import PBProblem, SolveConfig, solve_state
from jaxpbsa.pb.solver import pcg_solve


def _problem(n=17, dtype=jnp.float64):
    h = 0.5
    grid = GridSpec(origin=(-0.5 * (n - 1) * h,) * 3, shape=(n, n, n), h=h)
    x = (jnp.arange(n, dtype=dtype) - (n - 1) / 2) * h
    X, Y, Z = jnp.meshgrid(x, x, x, indexing="ij")
    inside = X ** 2 + Y ** 2 + Z ** 2 < 2.5 ** 2
    node = jnp.where(inside, 1.0, 80.0).astype(dtype)
    ex = 2 * node[1:] * node[:-1] / (node[1:] + node[:-1])
    ey = 2 * node[:, 1:] * node[:, :-1] / (node[:, 1:] + node[:, :-1])
    ez = 2 * node[:, :, 1:] * node[:, :, :-1] / (node[:, :, 1:] + node[:, :, :-1])
    k2 = jnp.where(inside, 0.0, 1.0).astype(dtype)
    b = jnp.zeros(grid.shape, dtype).at[8, 8, 8].set(1.0).at[9, 8, 8].set(-0.4)
    return grid, b, ex, ey, ez, k2


def test_chebyshev_correction_reduces_residual_and_is_symmetric():
    grid, b, ex, ey, ez, k2 = _problem()
    mask = jnp.ones(grid.shape, dtype=bool)
    mask = mask.at[0].set(False).at[-1].set(False)
    mask = mask.at[:, 0].set(False).at[:, -1].set(False)
    mask = mask.at[:, :, 0].set(False).at[:, :, -1].set(False)
    from jaxpbsa.pb.operator import jacobi_diagonal
    diag = jacobi_diagonal(ex, ey, ez, k2, grid.h)
    inv = jnp.where(mask, 1.0 / diag, 0.0)
    apply_a = lambda u: apply_operator(u, ex, ey, ez, k2, grid.h)
    lmax = estimate_lmax(apply_a, diag, mask)
    e = chebyshev_correction(apply_a, inv, b * mask, 3, lmax, lmax / 4.0)
    r0 = jnp.sqrt(jnp.sum((b * mask) ** 2))
    r1 = jnp.sqrt(jnp.sum(((b - apply_a(e)) * mask) ** 2))
    assert float(r1) < float(r0)

    x = jax.random.normal(jax.random.PRNGKey(2), grid.shape, jnp.float64) * mask
    y = jax.random.normal(jax.random.PRNGKey(3), grid.shape, jnp.float64) * mask
    mx = chebyshev_correction(apply_a, inv, x, 3, lmax, lmax / 4.0)
    my = chebyshev_correction(apply_a, inv, y, 3, lmax, lmax / 4.0)
    assert float(jnp.sum(x * my) - jnp.sum(mx * y)) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("kind", ["chebyshev", "dst"])
def test_preconditioner_is_spd_and_symmetric(kind):
    grid, b, ex, ey, ez, k2 = _problem()
    levels = build_levels(ex, ey, ez, k2, grid.h)
    mask = levels[0]["mask"]
    if kind == "chebyshev":
        pre = make_chebyshev_preconditioner(levels, degree=2, coarse_degree=10)
    else:
        pre = make_dst_preconditioner(ex, ey, ez, k2, grid.h)
    x = jax.random.normal(jax.random.PRNGKey(4), grid.shape, jnp.float64) * mask
    y = jax.random.normal(jax.random.PRNGKey(5), grid.shape, jnp.float64) * mask
    mx, my = pre(x), pre(y)
    assert float(jnp.sum(x * mx)) > 0.0
    assert float(jnp.sum(x * my) - jnp.sum(mx * y)) == pytest.approx(0.0, abs=1e-11)


def test_dst_preconditioner_inverts_constant_coefficient_operator():
    n, h, eps, kbar2 = 17, 0.5, 3.0, 0.2
    shape = (n, n, n)
    ex = jnp.full((n - 1, n, n), eps, jnp.float64)
    ey = jnp.full((n, n - 1, n), eps, jnp.float64)
    ez = jnp.full((n, n, n - 1), eps, jnp.float64)
    k2 = jnp.full(shape, kbar2, jnp.float64)
    pre = make_dst_preconditioner(ex, ey, ez, k2, h)
    r = jax.random.normal(jax.random.PRNGKey(6), shape, jnp.float64)
    r = r.at[0].set(0).at[-1].set(0)
    r = r.at[:, 0].set(0).at[:, -1].set(0)
    r = r.at[:, :, 0].set(0).at[:, :, -1].set(0)
    z = pre(r)
    az = apply_operator(z, ex, ey, ez, k2, h)
    np.testing.assert_allclose(np.asarray(az[1:-1, 1:-1, 1:-1]),
                               np.asarray(r[1:-1, 1:-1, 1:-1]), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("kind", ["chebyshev", "dst"])
def test_pcg_with_preconditioner_converges(kind):
    grid, b, ex, ey, ez, k2 = _problem()
    mask = jnp.ones(grid.shape, dtype=bool)
    mask = mask.at[0].set(False).at[-1].set(False)
    mask = mask.at[:, 0].set(False).at[:, -1].set(False)
    mask = mask.at[:, :, 0].set(False).at[:, :, -1].set(False)
    from jaxpbsa.pb.operator import jacobi_diagonal
    diag = jacobi_diagonal(ex, ey, ez, k2, grid.h)
    apply_a = lambda u: apply_operator(u, ex, ey, ez, k2, grid.h)
    if kind == "chebyshev":
        pre = make_chebyshev_preconditioner(build_levels(ex, ey, ez, k2, grid.h),
                                            coarse_degree=10)
    else:
        pre = make_dst_preconditioner(ex, ey, ez, k2, grid.h)
    u, it, rr, ok = pcg_solve(apply_a, b, jnp.zeros_like(b), diag, mask,
                              precond=pre, tol=1e-9, max_iter=5000)
    assert bool(ok)
    assert int(it) < 5000
