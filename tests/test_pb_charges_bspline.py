import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpbsa.pb.charges import (_bspline2_weight, _bspline4_weight,
                               assign_density_bspline, assign_density_bspline_vectorized,
                               interpolate_bspline)
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.observables import state_energy_volume_kT


def _bspline2(x):
    m2m = 1.0 - abs(x - 1.0) if 0.0 <= x <= 2.0 else 0.0
    m2 = 1.0 - abs(x - 2.0) if 1.0 <= x <= 3.0 else 0.0
    return 0.5 * x * m2m + 0.5 * (3.0 - x) * m2 if 0.0 <= x <= 3.0 else 0.0


def _bspline4(x):
    one6, one8, one24 = 1.0 / 6.0, 1.0 / 8.0, 1.0 / 24.0
    if 0.0 < x <= 1.0:
        m2 = x * x
        return one24 * m2 * m2
    if 1.0 < x <= 2.0:
        m = x - 1.0
        m2 = m * m
        return -one8 + one6 * x + m2 * (0.25 + one6 * m - one6 * m2)
    if 2.0 < x <= 3.0:
        m = x - 2.0
        m2 = m * m
        return -13.0 / 24.0 + 0.5 * x + m2 * (-0.25 - 0.5 * m + 0.25 * m2)
    if 3.0 < x <= 4.0:
        m = x - 3.0
        m2 = m * m
        return 47.0 / 24.0 - 0.5 * x + m2 * (-0.25 + 0.5 * m - one6 * m2)
    if 4.0 < x <= 5.0:
        m = x - 4.0
        m2 = m * m
        return 17.0 / 24.0 - one6 * x + m2 * (0.25 - one6 * m + one24 * m2)
    return 0.0


def _reference(coords, q, grid, order):
    """Literal translation of vpmg.c fillcoChargeSpline2 / fillcoPermanentMultipole."""
    out = np.zeros(grid.shape)
    lo = np.asarray(grid.origin)
    hi = lo + (np.asarray(grid.shape) - 1) * grid.h
    reach = 1 if order == 2 else 2
    weight = _bspline2 if order == 2 else _bspline4
    shift = 1.5 if order == 2 else 2.5
    for pos, charge in zip(coords, q):
        if np.any(pos <= lo - reach * grid.h) or np.any(pos >= hi + reach * grid.h):
            continue
        f = (pos - lo) / grid.h
        floor = np.floor(f).astype(int)
        ceil = np.ceil(f).astype(int)
        starts, stops = floor - reach, ceil + reach
        starts = np.maximum(starts, 0)
        stops = np.minimum(stops, np.asarray(grid.shape) - 1)
        scaled = charge / grid.h ** 3
        for i in range(starts[0], stops[0] + 1):
            mx = weight(shift + i - f[0])
            for j in range(starts[1], stops[1] + 1):
                my = weight(shift + j - f[1])
                for k in range(starts[2], stops[2] + 1):
                    mz = weight(shift + k - f[2])
                    out[i, j, k] += scaled * mx * my * mz
    return out


@pytest.mark.parametrize("order", [2, 4])
def test_bspline_assignment_matches_literal_c_reference(order):
    grid = GridSpec(origin=(-3.0, -2.5, -1.0), shape=(17, 15, 13), h=0.5)
    coords = np.array([[-2.13, -1.77, -0.36], [0.0, 0.0, 0.0], [1.21, 0.34, -0.49]])
    q = np.array([0.7, -0.4, 1.2])
    got = np.asarray(assign_density_bspline(jnp.asarray(coords), jnp.asarray(q), grid, order))
    np.testing.assert_array_equal(got, _reference(coords, q, grid, order))


@pytest.mark.parametrize("order", [2, 4])
def test_bspline_partition_of_unity_and_charge_conservation(order):
    grid = GridSpec(origin=(-5.0, -5.0, -5.0), shape=(21, 21, 21), h=0.5)
    rng = np.random.default_rng(12)
    coords = rng.uniform(-2.0, 2.0, (20, 3))
    q = rng.normal(size=20)
    rho = np.asarray(assign_density_bspline(jnp.asarray(coords), jnp.asarray(q), grid, order))
    np.testing.assert_allclose(rho.sum() * grid.h ** 3, q.sum(), rtol=0, atol=1e-12)


@pytest.mark.parametrize("order", [2, 4])
def test_bspline_boundary_drops_outside_nodes_like_apbs(order):
    grid = GridSpec(origin=(0.0, 0.0, 0.0), shape=(9, 9, 9), h=1.0)
    coords = np.array([[-0.5, 4.0, 4.0]])
    q = np.array([1.0])
    got = np.asarray(assign_density_bspline(jnp.asarray(coords), jnp.asarray(q), grid, order))
    np.testing.assert_array_equal(got, _reference(coords, q, grid, order))
    assert got.sum() * grid.h ** 3 < 1.0


def test_bspline_rejects_unknown_order():
    grid = GridSpec(origin=(0.0, 0.0, 0.0), shape=(5, 5, 5), h=1.0)
    with pytest.raises(ValueError, match="order"):
        assign_density_bspline(jnp.zeros((1, 3)), jnp.ones(1), grid, 3)


def test_state_energy_volume_is_half_rho_u_times_cell_volume():
    grid = GridSpec(origin=(0.0, 0.0, 0.0), shape=(3, 4, 5), h=0.5)
    rho = jnp.arange(60, dtype=jnp.float64).reshape(grid.shape) / 10
    u = jnp.arange(60, dtype=jnp.float64).reshape(grid.shape) / 7
    got = float(state_energy_volume_kT(u, rho, grid))
    assert got == pytest.approx(0.5 * float(jnp.sum(rho * u)) * grid.h ** 3, rel=1e-15)


@pytest.mark.parametrize("order", [2, 4])
def test_vectorized_bspline_assignment_matches_apbs_reference(order):
    grid = GridSpec(origin=(-3.0, -2.5, -1.0), shape=(17, 15, 13), h=0.5)
    coords = np.array([[-2.13, -1.77, -0.36], [0.0, 0.0, 0.0], [1.21, 0.34, -0.49]])
    q = np.array([0.7, -0.4, 1.2])
    got = np.asarray(assign_density_bspline_vectorized(jnp.asarray(coords), jnp.asarray(q), grid, order))
    ref = _reference(coords, q, grid, order)
    np.testing.assert_allclose(got, ref, rtol=0, atol=3e-16)


@pytest.mark.parametrize("order", [2, 4])
def test_bspline_interpolation_is_assignment_adjoint(order):
    grid = GridSpec(origin=(-3.0, -2.5, -1.0), shape=(17, 15, 13), h=0.5)
    coords = jnp.asarray([[-2.13, -1.77, -0.36], [0.0, 0.0, 0.0], [1.21, 0.34, -0.49]])
    q = jnp.asarray([0.7, -0.4, 1.2])
    phi = jax.random.normal(jax.random.PRNGKey(23), grid.shape, jnp.float64)
    rho = assign_density_bspline_vectorized(coords, q, grid, order)
    lhs = jnp.sum(q * interpolate_bspline(phi, coords, grid, order))
    rhs = grid.h ** 3 * jnp.sum(rho * phi)
    np.testing.assert_allclose(lhs, rhs, rtol=0, atol=2e-14)


@pytest.mark.parametrize("order,weight,shift,reach", [
    (2, _bspline2_weight, 1.5, 1),
    (4, _bspline4_weight, 2.5, 2),
])
def test_bspline_partition_derivative_is_zero_at_knots(order, weight, shift, reach):
    for fractional in (0.5, 1.5, 2.5):
        base = jnp.floor(fractional)

        def partition(x):
            f = x - base
            return sum(weight(shift + i - f) for i in range(-reach, reach + 2))

        x = jnp.asarray(fractional, jnp.float64)
        assert float(partition(x)) == pytest.approx(1.0, abs=1e-15)
        assert float(jax.grad(partition)(x)) == pytest.approx(0.0, abs=1e-14)
        delta = 1e-6
        fd = (partition(x + delta) - partition(x - delta)) / (2 * delta)
        assert float(fd) == pytest.approx(0.0, abs=1e-9)
