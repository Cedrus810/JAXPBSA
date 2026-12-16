import jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)
from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.pb.single_state import SolveConfig
for n, bc in ((32, "periodic"), (64, "periodic"), (128, "periodic"), (33, "neumann"), (65, "neumann"), (129, "neumann")):
    h = 0.05; L = n * h
    e = Engine(pb_model(2.0, salt_molar=0.15, boundary=bc), Grid((0.0,)*3, (n,)*3, h), 0.2, SolveConfig(tol=1e-5), dtype=jnp.float32)
    rng = np.random.default_rng(0); devs = []
    for k in range(10):
        na = 500
        x = rng.uniform(0.2 * L, 0.8 * L, (na, 3)); qq = rng.normal(size=na) * 0.5; qq -= qq.mean()
        c, q, r = e._internal(System.create(x, qq, np.full(na, 0.15)))
        f = e._lr.fields(c, q, r)
        devs.append(float(jnp.abs(jnp.sum(f.b)) / jnp.sum(jnp.abs(f.b))))
    print(n, bc, "max", f"{max(devs):.2e}", "median", f"{np.median(devs):.2e}", flush=True)
