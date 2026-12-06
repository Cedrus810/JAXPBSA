import jax, jax.numpy as jnp, numpy as np
from jaxpbsa.functional import LinearSalt, PBModel, lower, metric_constant
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.observables import state_energy_bspline_kT, state_energy_volume_kT
from jaxpbsa.pb.single_state import SolveConfig
G = GridSpec((-8.0, -8.0, -8.0), (33, 33, 33), 0.5)
cfg = SolveConfig(tol=1e-13, max_iter=20000)
for name, (c, q, r) in {"ion": (jnp.asarray([[0.13, 0.07, 0.21]]), jnp.asarray([1.0]), jnp.asarray([2.0])),
                        "dipole": (jnp.asarray([[-2.0, 0.13, 0.07], [2.0, -0.11, 0.05]]), jnp.asarray([1.0, -0.6]), jnp.asarray([1.8, 1.6]))}.items():
    m = PBModel(eps_in=2.0, electrolyte=LinearSalt(0.15))
    for tag, L in (("solv", lower(m, G, float(r.max()))), ("ref", lower(m.reference("zero"), G, float(r.max())))):
        f = jax.jit(L.fields)(c, q, r); u = L.solve(f, cfg).u
        J = float(L.energy(u, f)); half_all = float(0.5 * metric_constant(G.h) * jnp.sum(f.b * u))
        half_int = float(0.5 * metric_constant(G.h) * jnp.sum(jnp.where(L.mask, f.b * u, 0.0)))
        vol = float(state_energy_volume_kT(u, f.b * metric_constant(1.0), G)); pt = float(state_energy_bspline_kT(u, c, q, G, 4))
        print(name, tag, "J", J, "half_all", half_all, "half_int", half_int, "vol", vol, "bspline_pt", pt,
              "| J-pt", J - pt, "vol-pt", vol - pt, "rho_total*h3", float(jnp.sum(f.b) * metric_constant(G.h)), flush=True)
