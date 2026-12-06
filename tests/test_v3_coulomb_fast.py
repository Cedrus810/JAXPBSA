"""库仑边界闭式导数（functional/coulomb_fast.py，2026-12-06）对原写法（_blocked_atom_sum + 对点 jvp）。

容差依据 experiments/2026-12-06_jaxpbsa3_tails/check_cpu_f64_rows.json（small_dipole 行，相对最大值）× 10；
对点坐标的切线（lower 不用，custom_jvp 里实现了）依据同目录 probe_points_tangent.json × 10。
"""
import math

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import jaxpbsa.functional.lower  # noqa: E402,F401
import sys  # noqa: E402
from jaxpbsa.constants import BJERRUM_VAC  # noqa: E402
from jaxpbsa.functional.coulomb_fast import coulomb_sum, make_exterior  # noqa: E402

L = sys.modules["jaxpbsa.functional.lower"]


def _rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(a - b).max() / np.abs(b).max())


def _setup():
    from jaxpbsa.engine import Engine, System, pb_model
    from jaxpbsa.engine.api import Grid
    from jaxpbsa.pb.single_state import SolveConfig
    pos = np.array([[-0.2, 0.013, 0.007], [0.2, -0.011, 0.005]])
    eng = Engine(pb_model(1.0, 78.54, salt_molar=0.15, boundary="sdh"), Grid((-0.8, -0.8, -0.8), (33, 33, 33), 0.05),
                 0.18, SolveConfig(tol=1e-6, use_mg=True))
    return eng._lr, *eng._internal(System.create(pos, [1.0, -0.6], [0.18, 0.16]))


def _old_exterior(lr, coords, q, radii):
    tot = 0.0
    for pts, w, nrm in lr._faces:
        g, dg = jax.jvp(lambda p: BJERRUM_VAC * L._blocked_atom_sum(p, coords, q, radii, 0.0) / lr.model.eps_in, (pts,),
                        (jnp.broadcast_to(nrm, pts.shape),))
        tot = tot + jnp.sum(w * (-g * lr.model.eps_out * dg))
    return tot / (8.0 * math.pi * BJERRUM_VAC)


def test_shell_sum_matches_blocked_sum():
    lr, c, q, r = _setup()
    pts = lr.shell_xyz
    assert np.array_equal(np.asarray(coulomb_sum(pts, c, q)), np.asarray(L._blocked_atom_sum(pts, c, q, r, 0.0)))
    w = jnp.asarray(np.random.default_rng(1).standard_normal(pts.shape[0]))
    t = jnp.asarray(np.random.default_rng(2).standard_normal(c.shape))
    new = lambda x, qq: jnp.dot(w, coulomb_sum(pts, x, qq))  # noqa: E731
    old = lambda x, qq: jnp.dot(w, L._blocked_atom_sum(pts, x, qq, r, 0.0))  # noqa: E731
    gn, go = jax.grad(new, (0, 1))(c, q), jax.grad(old, (0, 1))(c, q)
    assert _rel(gn[0], go[0]) <= 4.3e-15 and _rel(gn[1], go[1]) <= 1.6e-15
    hn = jax.jvp(lambda x: jax.grad(new)(x, q), (c,), (t,))[1]
    ho = jax.jvp(lambda x: jax.grad(old)(x, q), (c,), (t,))[1]
    assert _rel(hn, ho) <= 2.3e-15


def test_exterior_matches_jvp_form():
    lr, c, q, r = _setup()
    a = BJERRUM_VAC / lr.model.eps_in
    wt = make_exterior(lr._faces)
    new = lambda x, qq: -lr.model.eps_out * a * a * wt(x, qq) / (8.0 * math.pi * BJERRUM_VAC)  # noqa: E731
    old = lambda x, qq: _old_exterior(lr, x, qq, r)  # noqa: E731
    assert _rel(new(c, q), old(c, q)) <= 1.3e-15
    assert float(lr.exterior_energy(c, q, r)) == float(new(c, q))  # lower 的库仑分支走闭式版
    gn, go = jax.grad(new, (0, 1))(c, q), jax.grad(old, (0, 1))(c, q)
    assert _rel(gn[0], go[0]) <= 4.5e-15 and _rel(gn[1], go[1]) <= 1.4e-15
    t = jnp.asarray(np.random.default_rng(2).standard_normal(c.shape))
    hn = jax.jvp(lambda x: jax.grad(new)(x, q), (c,), (t,))[1]
    ho = jax.jvp(lambda x: jax.grad(old)(x, q), (c,), (t,))[1]
    assert _rel(hn, ho) <= 5.0e-15


def test_points_tangent():
    lr, c, q, r = _setup()
    pts = lr.shell_xyz
    v = jnp.asarray(np.random.default_rng(4).standard_normal(pts.shape))
    tn = jax.jvp(lambda p: coulomb_sum(p, c, q), (pts,), (v,))[1]
    to = jax.jvp(lambda p: L._blocked_atom_sum(p, c, q, r, 0.0), (pts,), (v,))[1]
    assert _rel(tn, to) <= 6.2e-15  # probe_points_tangent.json 6.2e-16 × 10
