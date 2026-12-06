"""Fast32 路径计算图里的 f64 运算计数（energy_and_forces、hvp）。"""
import re
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.pb.single_state import SolveConfig

for bnd in ("sdh", "coulomb", "zero"):
    m = pb_model(1.0, 78.54, salt_molar=0.15, boundary=bnd)
    eng = Engine(m, Grid((-0.8,) * 3, (33,) * 3, 0.05), 0.18, SolveConfig(tol=1e-5, max_iter=20000), dtype=jnp.float32)
    s = System.create(jnp.asarray([[-0.2, 0.013, 0.007], [0.2, -0.011, 0.005]], jnp.float32),
                      jnp.asarray([1.0, -0.6], jnp.float32), jnp.asarray([0.18, 0.16], jnp.float32))
    txt = str(jax.make_jaxpr(eng.energy_and_forces)(s))
    lines = [l for l in txt.splitlines() if "f64" in l]
    print(bnd, "energy_and_forces f64 lines:", len(lines))
    for l in lines[:12]:
        print("   ", l.strip()[:160])
    o = jax.jit(eng.energy_and_forces)(s)
    print(bnd, "energy dtype", o["energy"].dtype, "forces dtype", o["forces"].dtype)
