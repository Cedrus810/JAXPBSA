import jax, jax.numpy as jnp, numpy as np
from jaxpbsa.pb import surface_spline as ss
for R, w in ((2.0, 0.3), (4.0, 0.3), (1.2, 0.3), (2.0, 0.1)):
    b, e = R - w, R + w
    d = jnp.linspace(b + 1e-9, e - 1e-9, 20001)
    v, _ = ss._char((d ** 2)[None, :], jnp.asarray([R]), w, 4)
    t = (d - b) / (e - b)
    sm = t ** 4 * (35 - 84 * t + 70 * t ** 2 - 20 * t ** 3)
    print(f"R={R} w={w}: max|APBS poly - septic smoothstep| = {float(jnp.abs(v[0] - sm).max()):.3e}", flush=True)
