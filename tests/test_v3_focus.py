"""3.0 可微 focusing（jaxpbsa/functional/focus.py；计划 docs/superpowers/plans/2026-12-07-interface-curvature-focus.md P1）。

容差依据：experiments/2026-12-08_focus_p1/check_small.log（181 CPU fp64，同一体系）——
细层 = 粗层时与单层 ½ρᵀΔu 差 0（逐位）；δ = 1e-4 Å 时斜率差分误差 1.7e-8、曲率（斜率的差分）误差 3.4e-6，
均随 δ² 下降。容差取实测 × 10（逐位相同的一项取 fp64 舍入量级 1e-12 相对）。
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from jaxpbsa.constants import KT_TO_KCAL  # noqa: E402
from jaxpbsa.functional.focus import (atoms_near_box, directional_derivatives, make_focus_energy,  # noqa: E402
                                      make_single_grid_energy)
from jaxpbsa.functional.lower import lower  # noqa: E402
from jaxpbsa.functional.model import LinearSalt, PBModel  # noqa: E402
from jaxpbsa.pb.charges import assign_density_bspline_vectorized  # noqa: E402
from jaxpbsa.pb.grid import GridSpec  # noqa: E402
from jaxpbsa.pb.single_state import SolveConfig  # noqa: E402

RMAX = 1.8
CFG = SolveConfig(tol=1e-11, max_iter=20000, use_mg=True)
MODEL = PBModel(eps_in=1.0, eps_out=78.54, swin=0.3, electrolyte=LinearSalt(0.15), ion_radius=2.0, boundary="sdh")
COARSE = GridSpec((-12.0, -12.0, -12.0), (49, 49, 49), 0.5)
FINE = GridSpec((-6.0, -6.0, -6.0), (49, 49, 49), 0.25)


@pytest.fixture(scope="module")
def cluster():
    rng = np.random.default_rng(0)
    c = jnp.asarray(rng.uniform(-2.5, 2.5, (8, 3)))
    q = jnp.asarray([0.6, -0.4, 0.3, -0.7, 0.5, -0.2, 0.4, -0.5])
    r = jnp.asarray(rng.uniform(1.3, 1.8, 8))
    d = jnp.asarray(rng.standard_normal((8, 3)))
    return c, q, r, d / jnp.linalg.norm(d)


def test_focus_fine_equals_coarse_reduces_to_single_grid(cluster):
    c, q, r, _ = cluster
    e = float(jax.jit(make_focus_energy(MODEL, COARSE, COARSE, RMAX, CFG, np.arange(8)))(c, q, r))
    ref = 0.0
    for sign, m in ((1.0, MODEL), (-1.0, MODEL.reference("coulomb"))):
        L = lower(m, COARSE, RMAX)
        f = L.fields(c, q, r)
        rho = assign_density_bspline_vectorized(c, q, COARSE, 4)
        ref += sign * 0.5 * COARSE.h ** 3 * float(jnp.sum(rho * L.solve(f, CFG).u))
    assert abs(e - ref * KT_TO_KCAL) <= 1e-12 * abs(e)


def test_focus_directional_derivatives_match_finite_differences(cluster):
    c, q, r, d = cluster
    idx = atoms_near_box(np.asarray(c), FINE, RMAX + 2.0 + 0.3 + 1.0)
    E = make_focus_energy(MODEL, COARSE, FINE, RMAX, CFG, idx)
    e, d1, d2 = jax.jit(lambda cc: directional_derivatives(E, cc, q, r, d))(c)
    Ej = jax.jit(E)
    gj = jax.jit(lambda cc: jax.jvp(lambda s: E(cc + s * d, q, r), (0.0,), (1.0,))[1])
    dl = 1e-4
    slope_fd = (float(Ej(c + dl * d, q, r)) - float(Ej(c - dl * d, q, r))) / (2 * dl)
    curv_fd = (float(gj(c + dl * d)) - float(gj(c - dl * d))) / (2 * dl)
    assert abs(slope_fd - float(d1)) <= 2e-7
    assert abs(curv_fd - float(d2)) <= 4e-5


def test_single_grid_energy_equals_degenerate_focus(cluster):
    """单网格基线（每态一次求解）与细层 = 粗层的两层版同值；容差取 fp64 舍入量级（相对 1e-12）。"""
    c, q, r, d = cluster
    e1 = float(jax.jit(make_single_grid_energy(MODEL, COARSE, RMAX, CFG))(c, q, r))
    e2 = float(jax.jit(make_focus_energy(MODEL, COARSE, COARSE, RMAX, CFG, np.arange(8)))(c, q, r))
    assert abs(e1 - e2) <= 1e-12 * abs(e2)
