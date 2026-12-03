"""3.10: 纯 JAX 延拓改写 (无 scatter) vs 现有 multigrid.prolong: 逐位比较与 GPU 计时。"""
import json, os, statistics, sys, time
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax, jax.numpy as jnp, numpy as np
sys.path.insert(0, "/home/ruigengji/JAXPBSA")
from jaxpbsa.pb.multigrid import prolong

def _prolong_axis_interleave(c, axis):
    c = jnp.moveaxis(c, axis, -1)
    mid = 0.5 * (c[..., :-1] + c[..., 1:])                       # 与现有实现同一算式
    pairs = jnp.stack([c[..., :-1], mid], axis=-1).reshape(c.shape[:-1] + (2 * c.shape[-1] - 2,))
    out = jnp.concatenate([pairs, c[..., -1:]], axis=-1)
    return jnp.moveaxis(out, -1, axis)

def prolong_interleave(e):
    for ax in (-3, -2, -1):
        e = _prolong_axis_interleave(e, ax)
    return e

def med(fn, x, reps=9):
    jax.block_until_ready(fn(x)); ts = []
    for _ in range(reps):
        t = time.perf_counter(); jax.block_until_ready(fn(x)); ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3

out = []
for dt in (jnp.float32, jnp.float64):
    for s in [(81, 81, 97), (41, 41, 49), (6, 6, 7)]:
        c = jax.random.normal(jax.random.PRNGKey(1), s, dt)
        a, b = np.asarray(jax.jit(prolong)(c)), np.asarray(jax.jit(prolong_interleave)(c))
        row = {"dtype": str(np.dtype(dt)), "coarse_shape": s, "bitwise_equal": bool(np.array_equal(a, b)),
               "max_abs_diff": float(np.max(np.abs(a - b))),
               "prolong_ms": med(jax.jit(prolong), c), "interleave_ms": med(jax.jit(prolong_interleave), c),
               "copy_fine_ms_reference": med(jax.jit(lambda x: x * 1.0001), jnp.asarray(a))}
        out.append(row); print(json.dumps(row), flush=True)
json.dump(out, open(os.path.join(os.path.dirname(__file__), "prolong_rewrite.json"), "w"), indent=1)
