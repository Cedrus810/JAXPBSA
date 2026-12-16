import jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)
from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.functional.lower import lower
from jaxpbsa.pb.single_state import SolveConfig
G16 = Grid((0.0,)*3, (16,)*3, 0.1); G17 = Grid((0.0,)*3, (17,)*3, 0.1)
ION = System.create(np.array([[0.8, 0.8, 0.8]]), np.array([1.0]), np.array([0.2]))
DIP = System.create(np.array([[0.6, 0.8, 0.8], [1.0, 0.81, 0.79]]), np.array([1.0, -1.0]), np.array([0.2, 0.18]))
for bc, g, s in (("periodic", G16, ION), ("neumann", G17, DIP)):
    for tol in (1e-5, 1e-6):
        o = Engine(pb_model(2.0, salt_molar=0.15, boundary=bc), g, 0.2, SolveConfig(tol=tol, max_iter=3000), dtype=jnp.float32).energy_and_forces(s)
        print(bc, tol, "status", [int(x) for x in o["status"]], "relres", [float(x) for x in o["relative_residual"]], "iters", [int(x) for x in o["iterations"]])
    e = Engine(pb_model(2.0, salt_molar=0.15, boundary=bc), g, 0.2, SolveConfig(tol=1e-5, max_iter=3000), dtype=jnp.float32)
    c, q, r = e._internal(s)
    f = e._lr.fields(c, q, r)
    print(bc, "fp32 ref compat |sum b|/sum|b|", float(jnp.abs(jnp.sum(f.b)) / jnp.sum(jnp.abs(f.b))))
    # 中性随机体系的 fp32 相容偏差分布
    rng = np.random.default_rng(0); devs = []
    for k in range(50):
        n = 20
        x = rng.uniform(0.3, 1.3, (n, 3)); qq = rng.normal(size=n); qq -= qq.mean()
        S = System.create(x, qq, np.full(n, 0.15))
        c, q, r = e._internal(S)
        f = e._lr.fields(c, q, r)
        devs.append(float(jnp.abs(jnp.sum(f.b)) / jnp.sum(jnp.abs(f.b))))
    print(bc, "fp32 neutral random max dev", max(devs), "median", np.median(devs))
