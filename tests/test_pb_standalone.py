import jax.numpy as jnp
import numpy as np

from jaxpbsa.constants import debye_kappa2
from jaxpbsa.pb import PBParams
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig, solve_state
from jaxpbsa.pb.standalone import problem_from_maps, solve_potential
from jaxpbsa.pb.charges import assign_density
from jaxpbsa.pb.surface import build_maps

F64 = jnp.float64
P = PBParams(eps_in=1.0, eps_out=78.54, ionic_strength_M=0.0, swin=0.0, tol=1e-9, max_iter=5000)


def _grid(n=33, h=0.5):
    return GridSpec(origin=(-0.5 * (n - 1) * h,) * 3, shape=(n, n, n), h=h)


def test_injected_maps_reproduce_self_built_path():
    g = _grid()
    c = jnp.asarray([[0.21, -0.13, 0.05], [1.9, 0.4, -0.3]], F64)
    q = jnp.asarray([0.7, -0.4], F64)
    r = jnp.asarray([1.8, 1.6], F64)
    out = solve_potential(c, q, r, g, P, cfg=SolveConfig(tol=1e-9, max_iter=5000))
    m = build_maps(c, r, g, P.eps_in, P.eps_out, P.probe_radius, P.ion_radius,
                   debye_kappa2(0.0, P.eps_out))
    prob = problem_from_maps(g, assign_density(c, q, g), m["eps_x"], m["eps_y"], m["eps_z"])
    u2 = solve_state(prob, g, SolveConfig(tol=1e-9, max_iter=5000)).u
    assert bool(out["converged"])
    # 依据: 同一离散问题、同一初值与容差, 只差 jit 与逐算子执行的舍入 (~1e-16), 经 PCG 放大到 ≲1e-12; 取 1e-8
    err = float(jnp.max(jnp.abs(out["u"] - u2)) / jnp.max(jnp.abs(u2)))
    assert err < 1e-8, err


def test_atom_outside_box_is_reported():
    g = _grid()
    c = jnp.asarray([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]], F64)
    q = jnp.asarray([1.0, 1.0], F64)
    r = jnp.asarray([2.0, 2.0], F64)
    out = solve_potential(c, q, r, g, P)
    assert int(out["n_atoms_outside"]) == 1
    np.testing.assert_allclose(float(out["charge_assigned"]), 1.0, rtol=1e-12)
    np.testing.assert_allclose(float(out["charge_input"]), 2.0, rtol=1e-12)


def test_all_zero_charges_give_zero_potential():
    g = _grid()
    c = jnp.asarray([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], F64)
    out = solve_potential(c, jnp.zeros(2, F64), jnp.asarray([1.8, 1.8], F64), g, P)
    assert bool(out["converged"])
    assert float(jnp.max(jnp.abs(out["u"]))) == 0.0
    assert float(out["energy_kT"]) == 0.0
