"""3.10: S4 复合物 (161x161x193, fp32) 上拆分 V-cycle 耗时, 用于选第一项 CUDA 算子。

用法: python vcycle_breakdown.py [OUT_DIR]；默认写脚本所在目录。
"""
import json, os, statistics, sys, time
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax, jax.numpy as jnp, numpy as np
ROOT = "/home/ruigengji/JAXPBSA"; sys.path.insert(0, ROOT)
import jaxpbsa
from jaxpbsa.pb import PBParams, make_grid
from jaxpbsa.pb.assemble import assemble_solvent, make_statics
from jaxpbsa.pb.multigrid import build_levels, _smooth, _apply, v_cycle, restrict, prolong
from jaxpbsa.openmm_io import load_canonical

def med(fn, *a, reps=7):
    jax.block_until_ready(fn(*a)); ts = []
    for _ in range(reps):
        t = time.perf_counter(); jax.block_until_ready(fn(*a)); ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3

d = load_canonical(root=ROOT)
xyz, q, r = (np.asarray(d[k]) for k in ("positions_A", "charge", "radii"))
g = make_grid(xyz[None], 0.5, padding=20.0); p = PBParams(precond="mg")
st = make_statics(g, r, p); dt = jaxpbsa.dtype()
prob, _ = jax.jit(lambda c, qq, rr: assemble_solvent(c, qq, rr, st, p))(*(jnp.asarray(a, dt) for a in (xyz, q, r)))
lv = build_levels(prob.eps_x, prob.eps_y, prob.eps_z, prob.kbar2, g.h, min_n=p.mg_min_n)
rhs = prob.b * lv[0]["mask"]; z = jnp.zeros_like(rhs)
out = {"levels": [list(l["kbar2"].shape) for l in lv]}
out["apply_fine_ms"] = med(jax.jit(lambda u: _apply(lv[0], u)), rhs)
out["smooth1_fine_ms"] = med(jax.jit(lambda u, b: _smooth(lv[0], u, b, 1)), z, rhs)
for i, l in enumerate(lv):
    zz = jnp.zeros(l["kbar2"].shape, dt)
    out[f"smooth{p.mg_nu}_level{i}_ms"] = med(jax.jit(lambda u, b, l=l: _smooth(l, u, b, p.mg_nu)), zz, zz + 1.0)
cl = lv[-1]; zc = jnp.zeros(cl["kbar2"].shape, dt)
out["coarse_solve_ms"] = med(jax.jit(lambda u, b: _smooth(cl, u, b, p.mg_coarse_sweeps)), zc, zc + 1.0)
out["restrict_prolong_fine_ms"] = med(jax.jit(lambda x: prolong(restrict(x))), rhs)
rc = jax.jit(restrict)(rhs)
out["coarse_tail_level1_ms"] = med(jax.jit(lambda b: v_cycle(lv, jnp.zeros_like(b), b, level=1,
                                                               nu1=p.mg_nu, nu2=p.mg_nu,
                                                               coarse_sweeps=p.mg_coarse_sweeps)), rc)
out["vcycle_ms"] = med(jax.jit(lambda b: v_cycle(lv, jnp.zeros_like(b), b, nu1=p.mg_nu, nu2=p.mg_nu,
                                                  coarse_sweeps=p.mg_coarse_sweeps)), rhs)
txt = jax.jit(lambda b: v_cycle(lv, jnp.zeros_like(b), b, nu1=p.mg_nu, nu2=p.mg_nu,
                                coarse_sweeps=p.mg_coarse_sweeps)).lower(rhs).compile().as_text()
out["vcycle_hlo_fusions"] = txt.count(" fusion(")
out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(__file__)
os.makedirs(out_dir, exist_ok=True)
json.dump(out, open(os.path.join(out_dir, "vcycle_breakdown.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
