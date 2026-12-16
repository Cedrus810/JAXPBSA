import jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)
from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.pb.single_state import SolveConfig
eng = Engine(pb_model(2.0, salt_molar=0.15, boundary="sdh"), Grid((-0.8,)*3, (33,)*3, 0.05), 0.18, SolveConfig(tol=1e-10, max_iter=2000, use_mg=True))
P = np.array([[0.0, 0.0, 0.0], [0.2, -0.011, 0.005]]); Qv = np.array([1.0, -0.6]); Rv = np.array([0.18, 0.16])
cases = {"pos inf": (np.array([[np.inf,0,0],[0.2,-0.011,0.005]]), Qv, Rv), "pos far 1e30": (np.array([[1e30,0,0],[0.2,-0.011,0.005]]), Qv, Rv),
         "charge nan": (P, np.array([np.nan, -0.6]), Rv), "radius nan": (P, Qv, np.array([np.nan, 0.16])), "radius inf": (P, Qv, np.array([np.inf, 0.16]))}
for k, (p, q, r) in cases.items():
    rep = eng.observable_grad(System.create(p, q, r), lambda u, x: jnp.sum(u * u))
    print(k, bool(rep["grad_valid"]), float(rep["value"]) if "value" in rep else None, bool(jnp.all(jnp.isfinite(rep["grad_positions"]))))
