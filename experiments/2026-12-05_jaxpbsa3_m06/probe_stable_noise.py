import jax, jax.numpy as jnp, numpy as np
from jaxpbsa.functional.surface import spline_accessibility_stable
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.surface_spline import spline_accessibility, spline_offsets
G = GridSpec((-8.0, -8.0, -8.0), (33, 33, 33), 0.5)
for name, (c, r) in {"ion": (jnp.asarray([[0.13, 0.07, 0.21]]), jnp.asarray([2.0])),
                     "dipole": (jnp.asarray([[-2.0, 0.13, 0.07], [2.0, -0.11, 0.05]]), jnp.asarray([1.8, 1.6]))}.items():
    off = spline_offsets(float(r.max()), 0.3, 2.0, G.h)
    se = spline_accessibility_stable(c, r, G, 0.3, 2.0, 4, off)
    sj = jax.jit(lambda cc: spline_accessibility_stable(cc, r, G, 0.3, 2.0, 4, off))(c)
    s2 = jax.jit(lambda cc: spline_accessibility(cc, r, G, 0.3, 2.0, 4, off))(c)
    for k in ("s_x", "s_y", "s_z", "access"):
        print(name, k, "stable eager-jit", float(jnp.abs(se[k] - sj[k]).max()), "| stable vs 2.0(jit)", float(jnp.abs(sj[k] - s2[k]).max()), flush=True)
