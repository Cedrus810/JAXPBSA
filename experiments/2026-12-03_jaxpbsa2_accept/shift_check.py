"""验收核对: 平移到公共原点 vs 各自原点, 势的最大相对差与迭代数 (CPU fp64)。"""
import numpy as np, jax.numpy as jnp
import jaxpbsa
from jaxpbsa.pb import PBParams, make_grid
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.standalone import solve_potential
rng = np.random.default_rng(7)
P = PBParams(eps_in=1.0, eps_out=78.54, ionic_strength_M=0.15, swin=0.5, tol=1e-9, max_iter=5000)
base = rng.normal(0, 2.0, (12, 3)); q = rng.normal(0, 0.4, 12); r = rng.uniform(1.3, 2.0, 12)
for k, off in enumerate([np.array([0.137, -0.291, 0.053]), np.array([3.71, 1.19, -2.43])]):
    c = base + off
    g = make_grid(c[None], 0.5, padding=8.0)
    common = GridSpec(origin=(-12.0, -12.0, -12.0), shape=g.shape, h=g.h)
    shift = np.asarray(common.origin) - np.asarray(g.origin)
    a = solve_potential(jnp.asarray(c), jnp.asarray(q), jnp.asarray(r), g, P)
    b = solve_potential(jnp.asarray(c + shift), jnp.asarray(q), jnp.asarray(r), common, P)
    ua, ub = np.asarray(a["u"]), np.asarray(b["u"])
    print(f"mol{k} shape={g.shape} shift={np.round(shift,4)} max_rel={np.max(np.abs(ua-ub))/np.max(np.abs(ua)):.3e} "
          f"bitwise={np.array_equal(ua,ub)} iters={int(a['iters'])}/{int(b['iters'])} dE={float(a['energy_kT'])-float(b['energy_kT']):.3e}")
