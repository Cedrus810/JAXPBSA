"""生产入口 make_frame_solver 下新默认 (mg_coarse="dense") 与 "sweeps" 的完整单帧 (S4 复合物, fp32)。"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dense_coarse import *
from jaxpbsa.pb import make_frame_solver
name, xyz, q, r, h, pad = next(systems())
g = make_grid(xyz[None], h, padding=pad); dt = jaxpbsa.dtype()
args = tuple(jnp.asarray(a, dt) for a in (xyz, q, r))
out = {"system": name, "default_mg_coarse": PBParams().mg_coarse}
fs = {m: make_frame_solver(g, r, PBParams(precond="mg", mg_coarse=m)).jitted for m in ("dense", "sweeps")}
for m, f in fs.items():
    o = f(*args)
    out[m] = {"g_pb": float(o["g_pb"]), "converged": bool(o["converged"]), "runs_ms": []}
for _ in range(30):                      # 交替执行, 两种模式受同样的漂移影响
    for m, f in fs.items():
        t = time.perf_counter(); jax.block_until_ready(f(*args)); out[m]["runs_ms"].append((time.perf_counter() - t) * 1e3)
for m in fs:
    ts = out[m]["runs_ms"]
    out[m]["median_ms"], out[m]["min_ms"] = statistics.median(ts), min(ts)
json.dump(out, open(os.path.join(HERE, "frame_default.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
