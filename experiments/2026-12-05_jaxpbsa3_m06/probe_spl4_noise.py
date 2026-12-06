import jax, jax.numpy as jnp, numpy as np
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.surface_spline import spline_accessibility, spline_offsets
G = GridSpec((-8.0, -8.0, -8.0), (33, 33, 33), 0.5)
c, r = jnp.asarray([[0.13, 0.07, 0.21]]), jnp.asarray([2.0])
off = spline_offsets(2.0, 0.3, 2.0, G.h)
for order in (2, 4):
    fe = spline_accessibility(c, r, G, 0.3, 2.0, order, off)
    fj = jax.jit(lambda cc: spline_accessibility(cc, r, G, 0.3, 2.0, order, off))(c)
    for k in ("s_x", "access"):
        d = np.abs(np.asarray(fe[k]) - np.asarray(fj[k])); i = np.unravel_index(d.argmax(), d.shape)
        print(f"spl{order} {k}: max|eager-jit| {d.max():.3e} at s={float(np.asarray(fe[k])[i]):.6f}; "
              f"n_diff {(d > 0).sum()}; values in (0,1): {int(((np.asarray(fe[k]) > 0) & (np.asarray(fe[k]) < 1)).sum())}", flush=True)
# 单原子特征函数本身：eager vs jit
from jaxpbsa.pb import surface_spline as ss
d = jnp.linspace(1.6, 2.4, 2001) ** 2
R = jnp.full_like(d, 2.0)
for order in (2, 4):
    se, _ = ss._char(d, R, 0.3, order); sj, _ = jax.jit(lambda dd: ss._char(dd, R, 0.3, order))(d)
    print(f"_char spl{order}: max|eager-jit| {float(jnp.abs(se - sj).max()):.3e}; min s>0 {float(jnp.min(jnp.where(se > 0, se, 9))):.3e}", flush=True)
