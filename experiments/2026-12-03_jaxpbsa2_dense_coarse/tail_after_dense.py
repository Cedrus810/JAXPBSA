"""稠密化后第 1 层起的粗层尾部还剩多少 (S4 复合物, fp32)。与 profile_after_prolong 的 coarse_tail_level1_ms 同口径。"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dense_coarse import *
name, xyz, q, r, h, pad = next(systems())
g, p, st, c, qq, prob, _ = setup(xyz, q, r, h, pad)
kw = dict(nu1=p.mg_nu, nu2=p.mg_nu, coarse_sweeps=p.mg_coarse_sweeps)
lv = build_levels(prob.eps_x, prob.eps_y, prob.eps_z, prob.kbar2, g.h, min_n=p.mg_min_n)
k, cols = jax.jit(lambda l: build_dense_tail(l, max_n=1024, **kw))(lv); k = int(k)
b = restrict(prob.b * lv[0]["mask"])
out = {"system": name, "dense_level": k}
out["tail_level1_sweeps"] = med(jax.jit(lambda bb: v_cycle(lv, jnp.zeros_like(bb), bb, level=1, **kw)), b)
out["tail_level1_dense"] = med(jax.jit(lambda cc, bb: v_cycle(lv, jnp.zeros_like(bb), bb, level=1, dense=(k, cc), **kw)), cols, b)
out["copy_level1"] = med(jax.jit(lambda bb: bb * 2.0), b)
json.dump(out, open(os.path.join(HERE, "tail_after_dense.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
