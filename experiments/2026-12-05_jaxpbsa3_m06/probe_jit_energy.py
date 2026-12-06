import jax, jax.numpy as jnp, numpy as np
from jaxpbsa.functional import LinearSalt, PBModel, lower
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig
G = GridSpec((-8.0, -8.0, -8.0), (33, 33, 33), 0.5)
cfg = SolveConfig(tol=1e-13, max_iter=20000)
c, q, r = jnp.asarray([[0.13, 0.07, 0.21]]), jnp.asarray([1.0]), jnp.asarray([2.0])
m = PBModel(eps_in=2.0, electrolyte=LinearSalt(0.15))
for tag, L in (("solv", lower(m, G, 2.0)), ("ref", lower(m.reference("zero"), G, 2.0))):
    f = jax.jit(L.fields)(c, q, r)
    u_e = L.solve(f, cfg).u
    u_j = jax.jit(lambda ff: L.solve(ff, cfg).u)(f)
    u_jj = jax.jit(lambda cc: L.solve(L.fields(cc, q, r), cfg).u)(c)
    print(tag, "E(eager u) eager", float(L.energy(u_e, f)), "jitE", float(jax.jit(L.energy)(u_e, f)),
          "| E(jit-solve u)", float(L.energy(u_j, f)), "| E(fields+solve in one jit)", float(L.energy(u_jj, f)),
          "max|u_e-u_jj|", float(jnp.abs(u_e - u_jj).max()), flush=True)
