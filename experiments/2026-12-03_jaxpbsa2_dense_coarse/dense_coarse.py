"""3.10 第二项门控 (设计稿 docs/JAXPBSA_2_0_DESIGN_3_9_TO_4.md §2.7 (1)): 纯 JAX 稠密粗层尾部。

用法: python dense_coarse.py MODE      MODE = primitive | sweeps | dense
  primitive: 尾部原语对拍 (fp32 稠密 / fp32 逐次 / fp64 逐次参考) + 尾部与 V-cycle 计时
  sweeps / dense: 端到端 solve_state (分别进程跑, 峰值显存互不污染)
输出写脚本所在目录 <MODE>.json。体系与网格同 scripts/profile_pb2.py。
"""
import json, os, statistics, sys, time
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax, jax.numpy as jnp, numpy as np
ROOT = "/home/ruigengji/JAXPBSA"; sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import jaxpbsa
from jaxpbsa.pb import PBParams, make_grid
from jaxpbsa.pb.assemble import (assemble_reference, assemble_solvent, make_statics,
                                 reference_config, solvent_config)
from jaxpbsa.pb.multigrid import build_levels, build_dense_tail, restrict, v_cycle, _apply_dense_tail
from jaxpbsa.pb.observables import reaction_energy_kcal
from jaxpbsa.pb.single_state import solve_state
from profile_pb2 import systems
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))


def med(fn, *a, reps=7):
    t = time.perf_counter(); jax.block_until_ready(fn(*a)); first = time.perf_counter() - t
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); jax.block_until_ready(fn(*a)); ts.append(time.perf_counter() - t)
    return {"first_ms": first * 1e3, "steady_ms": statistics.median(ts) * 1e3, "min_ms": min(ts) * 1e3}


def setup(xyz, q, r, h, pad):
    dt = jaxpbsa.dtype()
    g = make_grid(xyz[None], h, padding=pad); p = PBParams(precond="mg")
    st = make_statics(g, r, p)
    c, qq, rr = (jnp.asarray(a, dt) for a in (xyz, q, r))
    prob, maps = jax.jit(lambda c, qq, rr: assemble_solvent(c, qq, rr, st, p))(c, qq, rr)
    return g, p, st, c, qq, prob, maps


def primitive(name, xyz, q, r, h, pad):
    g, p, st, c, qq, prob, _ = setup(xyz, q, r, h, pad)
    kw = dict(nu1=p.mg_nu, nu2=p.mg_nu, coarse_sweeps=p.mg_coarse_sweeps)
    lv = build_levels(prob.eps_x, prob.eps_y, prob.eps_z, prob.kbar2, g.h, min_n=p.mg_min_n)
    k, cols = jax.jit(lambda l: build_dense_tail(l, max_n=1024, **kw))(lv)
    k = int(k)
    b = prob.b * lv[0]["mask"]
    for _ in range(k):
        b = restrict(b)
    tail_s = jax.jit(lambda bb: v_cycle(lv, jnp.zeros_like(bb), bb, level=k, **kw))
    tail_d = jax.jit(lambda cc, bb: _apply_dense_tail(cc, bb))
    es, ed = np.asarray(tail_s(b)), np.asarray(tail_d(cols, b))
    lv64 = build_levels(*(x.astype(jnp.float64) for x in (prob.eps_x, prob.eps_y, prob.eps_z, prob.kbar2)),
                        g.h, min_n=p.mg_min_n)
    b64 = b.astype(jnp.float64)
    e64 = np.asarray(jax.jit(lambda bb: v_cycle(lv64, jnp.zeros_like(bb), bb, level=k, **kw))(b64))
    _, cols64 = jax.jit(lambda l: build_dense_tail(l, max_n=1024, **kw))(lv64)
    ed64 = np.asarray(_apply_dense_tail(cols64, b64))
    peak = np.abs(e64).max()
    asym = np.asarray(cols); asym = np.abs(asym - asym.T).max() / np.abs(asym).max()
    rhs0 = prob.b * lv[0]["mask"]
    vs = jax.jit(lambda bb: v_cycle(lv, jnp.zeros_like(bb), bb, **kw))
    vd = jax.jit(lambda cc, bb: v_cycle(lv, jnp.zeros_like(bb), bb, dense=(k, cc), **kw))
    zs, zd = np.asarray(vs(rhs0)), np.asarray(vd(cols, rhs0))
    return {"system": name, "levels": [list(l["kbar2"].shape) for l in lv], "dense_level": k,
            "dense_n": int(cols.shape[0]),
            "tail_maxdiff_dense_vs_sweeps_over_peak64": float(np.abs(ed - es).max() / peak),
            "tail_maxerr_sweeps32_vs_fp64_over_peak64": float(np.abs(es - e64).max() / peak),
            "tail_maxerr_dense32_vs_fp64_over_peak64": float(np.abs(ed - e64).max() / peak),
            "tail_fp64_dense_vs_sweeps_over_peak64": float(np.abs(ed64 - e64).max() / peak),
            "cols_fp32_asymmetry_over_max": float(asym),
            "vcycle_maxdiff_dense_vs_sweeps_over_peak": float(np.abs(zd - zs).max() / np.abs(zs).max()),
            "time_tail_sweeps": med(tail_s, b), "time_tail_dense": med(tail_d, cols, b),
            "time_build_dense": med(jax.jit(lambda l: build_dense_tail(l, max_n=1024, **kw)), lv),
            "time_vcycle_sweeps": med(vs, rhs0), "time_vcycle_dense": med(vd, cols, rhs0)}


def end_to_end(name, xyz, q, r, h, pad, mode):
    g, p, st, c, qq, prob, maps = setup(xyz, q, r, h, pad)
    cfg = replace(solvent_config(st, p), mg_coarse=mode)
    f = jax.jit(lambda pr: solve_state(pr, g, cfg))
    t = med(f, prob)
    sol = f(prob)
    cfg_r = reference_config(st, p)
    prob_r = jax.jit(lambda c, qq, b: assemble_reference(c, qq, b, maps, st, p))(c, qq, prob.b)
    ur = jax.jit(lambda pr: solve_state(pr, g, cfg_r))(prob_r).u
    dg = float(reaction_energy_kcal(sol.u, ur, c, qq, g))
    np.save(os.path.join(HERE, f"u_{name}_{mode}.npy"), np.asarray(sol.u))
    return {"system": name, "mode": mode, "grid": list(g.shape), "iters": int(sol.iters),
            "relres": float(sol.relres), "converged": bool(sol.converged), "dG_pb_kcal": dg,
            "time_solve": t, "peak_bytes": (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use")}


def main():
    mode = sys.argv[1]
    d = jax.devices()[0]
    out = {"device": getattr(d, "device_kind", str(d)), "dtype": str(jaxpbsa.dtype()), "results": []}
    for sysargs in systems():
        res = primitive(*sysargs) if mode == "primitive" else end_to_end(*sysargs, mode)
        out["results"].append(res)
        print(json.dumps(res), flush=True)
        json.dump(out, open(os.path.join(HERE, f"{mode}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
