"""3.10 审查第 1 条: 各层 restrict / prolong 分开计时 (S4 复合物层级形状, fp32, 2080 Ti)。"""
import json, os, statistics, sys, time
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax, jax.numpy as jnp
sys.path.insert(0, "/home/ruigengji/JAXPBSA")
from jaxpbsa.pb.multigrid import restrict, prolong
def med(fn, x, reps=9):
    jax.block_until_ready(fn(x)); ts = []
    for _ in range(reps):
        t = time.perf_counter(); jax.block_until_ready(fn(x)); ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3
shapes = [(161, 161, 193), (81, 81, 97), (41, 41, 49), (21, 21, 25), (11, 11, 13)]
key = jax.random.PRNGKey(0); out = []
for s in shapes:
    fine = jax.random.normal(key, s, jnp.float32)
    coarse = jax.random.normal(key, tuple((n - 1) // 2 + 1 for n in s), jnp.float32)
    out.append({"fine_shape": s, "restrict_ms": med(jax.jit(restrict), fine),
                "prolong_ms": med(jax.jit(prolong), coarse),
                "copy_ms_reference": med(jax.jit(lambda x: x * 1.0001), fine)})
    print(json.dumps(out[-1]), flush=True)
json.dump(out, open(os.path.join(os.path.dirname(__file__), "transfer_split.json"), "w"), indent=1)
