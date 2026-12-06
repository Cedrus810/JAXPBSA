"""3.0 checkpoint 分块边界和 vs 2.0 coulomb/mdh_boundary_values：取值与梯度一致性。"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from jaxpbsa.constants import BJERRUM_VAC
from jaxpbsa.functional.lower import _blocked_atom_sum
from jaxpbsa.pb.boundary import mdh_boundary_values
from jaxpbsa.pb.operator import coulomb_boundary_values

rng = np.random.default_rng(0)
pts = jnp.asarray(rng.uniform(-20, 20, (3000, 3)))
c = jnp.asarray(rng.uniform(-8, 8, (300, 3)))
q = jnp.asarray(rng.normal(0, 0.5, 300))
r = jnp.asarray(rng.uniform(1, 2, 300))
a = coulomb_boundary_values(pts, c, q, 2.0)
b = BJERRUM_VAC * _blocked_atom_sum(pts, c, q, r, 0.0) / 2.0
print("coulomb values max|diff|", float(jnp.abs(a - b).max()), "bitwise", bool(jnp.array_equal(a, b)))
k = 0.12
a = mdh_boundary_values(pts, c, q, r, 78.54, k)
b = BJERRUM_VAC * _blocked_atom_sum(pts, c, q, r, k) / 78.54
print("mdh values max|diff|", float(jnp.abs(a - b).max()), "bitwise", bool(jnp.array_equal(a, b)))
w = jnp.asarray(rng.normal(size=3000))
ga = jax.grad(lambda x: jnp.dot(w, coulomb_boundary_values(pts, x, q, 2.0)))(c)
gb = jax.grad(lambda x: jnp.dot(w, BJERRUM_VAC * _blocked_atom_sum(pts, x, q, r, 0.0) / 2.0))(c)
print("coulomb grad max rel diff", float(jnp.abs(ga - gb).max() / jnp.abs(ga).max()))
