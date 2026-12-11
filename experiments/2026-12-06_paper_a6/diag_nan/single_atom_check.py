"""单原子复现：面节点落在 spl4 过渡带最外缘（t ≈ 1e-8），fp32 下 Σε 对原子坐标的二阶导。
old = 修复前的判零规则（v <= 0），new = 现行 functional.surface。"""
import jax
import jax.numpy as jnp
import numpy as np

import jaxpbsa.functional.surface as S
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.surface_spline import _product_map
from jaxpbsa.pb.surface_spline import spline_offsets

h, R, w = 0.5, 1.5, 0.3
g = GridSpec((0.0, 0.0, 0.0), (17, 17, 17), h)
# x 面节点在 (4.25, 4.0, 4.0)；原子沿 x 放在 d = R − w + 2w·t 处
t = 1e-8
x0 = np.array([4.25 - (R - w + 2 * w * t), 4.0, 4.0])
offs = spline_offsets(R, w, 0.0, h)


def old_char(d2, rad, ww, order):
    rad = rad[:, None]
    inner = jnp.maximum(0.0, rad - ww)
    band = (d2 > inner * inner) & (d2 < (rad + ww) ** 2)
    core = d2 <= inner * inner
    d = jnp.sqrt(jnp.where(band, d2, 1.0))
    tt = jnp.clip((d - (rad - ww)) / (2.0 * ww), 0.0, 1.0)
    v = jnp.clip(tt ** 4 * (35.0 + tt * (-84.0 + tt * (70.0 - 20.0 * tt))), 0.0, 1.0)
    return jnp.where(band, v, jnp.where(core, 0.0, 1.0)), core | (band & (v <= 0.0))


hits = []
for k in range(-5, 40):
    xk = x0.copy(); xk[0] -= k * 1e-7
    row = {"k": k}
    for dt in (jnp.float32, jnp.float64):
        for name, fn in (("old", old_char), ("new", S._char_stable)):
            orig = S._char_stable
            S._char_stable = fn
            f = lambda c: jnp.sum(S.spline_maps_stable(c[None], jnp.asarray([R], dt), g, 1.0, 78.54, w, 0.0, 0.0, 4, offs)["eps_x"])  # noqa: E731
            H = jax.hessian(f)(jnp.asarray(xk, dt))
            hv = jax.jvp(jax.grad(f), (jnp.asarray(xk, dt),), (jnp.ones(3, dt),))[1]
            S._char_stable = orig
            row[f"{dt.__name__}_{name}"] = bool(jnp.isfinite(H).all() & jnp.isfinite(hv).all())
    hits.append(row)
    print(row, flush=True)
print("old f32 nonfinite at k =", [r["k"] for r in hits if not r["float32_old"]])
print("new f32 nonfinite at k =", [r["k"] for r in hits if not r["float32_new"]])
print("f64 nonfinite (old/new) =", [r["k"] for r in hits if not (r["float64_old"] and r["float64_new"])])
