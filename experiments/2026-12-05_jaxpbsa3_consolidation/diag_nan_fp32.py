"""诊断：(1) 单离子 sdh 力 NaN 的来源；(2) dtype=float32 时能量变成 float64 的来源。"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.pb.boundary import apbs_solute_center_radius
from jaxpbsa.pb.single_state import SolveConfig

g = jax.grad(lambda c: apbs_solute_center_radius(c, jnp.array([2.0]))[1])(jnp.zeros((1, 3)))
print("d radius / d coords (single atom):", np.asarray(g))
for bnd in ("sdh", "mdh", "coulomb", "zero"):
    eng = Engine(pb_model(1.0, 78.54, salt_molar=0.15, boundary=bnd), Grid((-0.8,) * 3, (33,) * 3, 0.05), 0.2,
                 SolveConfig(tol=1e-10, max_iter=20000))
    r = eng.energy_and_forces(System.create(np.array([[0.01, 0.02, 0.0]]), [1.0], [0.2]))
    print(bnd, "F:", np.asarray(r["forces"]))

eng = Engine(pb_model(1.0, 78.54, salt_molar=0.15, boundary="sdh"), Grid((-0.8,) * 3, (33,) * 3, 0.05), 0.18,
             SolveConfig(tol=1e-5, max_iter=20000), dtype=jnp.float32)
s = System.create(jnp.asarray([[-0.2, 0.013, 0.007], [0.2, -0.011, 0.005]], jnp.float32),
                  jnp.asarray([1.0, -0.6], jnp.float32), jnp.asarray([0.18, 0.16], jnp.float32))
c, q, r = eng._internal(s)
L = eng._ls
f = L.fields(c, q, r)
print("fields dtypes:", {k: str(getattr(f, k).dtype) for k in f.__dataclass_fields__} if hasattr(f, "__dataclass_fields__") else [str(x.dtype) for x in jax.tree_util.tree_leaves(f)])
res = L.solve(f, eng.solver)
print("u dtype:", res.u.dtype)
print("energy dtype:", L.energy(res.u, f).dtype, " exterior dtype:", L.exterior_energy(c, q, r).dtype)
