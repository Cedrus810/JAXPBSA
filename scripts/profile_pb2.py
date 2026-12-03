#!/usr/bin/env python
"""JAXPBSA 2.0 Task 3.10 第一步: 分阶段 profiling (设计稿 docs/JAXPBSA_2_0_DESIGN_3_9_TO_4.md §2.2)。

现有 scripts/profile_stages.py 保留不动; 本脚本按 2.0 的单态核心分阶段计时, 多体系、写 JSON/HLO。

用法: python scripts/profile_pb2.py [OUT_DIR] [--precond mg|jacobi|both]
口径:
  * first  = 第一次调用 (含 tracing + XLA 编译 + 执行), 秒
  * steady = 之后 5 次的中位数 (每次 block_until_ready), 秒; 另给最小值
  * peak   = device.memory_stats()["peak_bytes_in_use"] 在该阶段之后的累计峰值 (单调, 不是阶段增量)
  * HLO    = 稳态最慢的三个阶段导出编译后 HLO, 统计 fusion / while / custom-call 个数
"""
import json
import os
import statistics
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import jaxpbsa  # noqa: E402
from jaxpbsa.constants import debye_kappa2  # noqa: E402
from jaxpbsa.pb import PBParams, make_frame_solver, make_grid  # noqa: E402
from jaxpbsa.pb.assemble import (assemble_reference, assemble_solvent, make_statics,  # noqa: E402
                                 reference_config, solvent_config)
from jaxpbsa.pb.charges import assign_density, source_term  # noqa: E402
from jaxpbsa.pb.multigrid import build_levels  # noqa: E402
from jaxpbsa.pb.observables import reaction_energy_kcal  # noqa: E402
from jaxpbsa.pb.operator import (coulomb_boundary_values, dh_boundary_values)  # noqa: E402
from jaxpbsa.pb.single_state import SolveConfig, solve_state  # noqa: E402
from jaxpbsa.pb.surface import build_maps  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def measure(fn, *args, reps=5):
    t0 = time.perf_counter()
    jax.block_until_ready(fn(*args))
    first = time.perf_counter() - t0
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*args))
        ts.append(time.perf_counter() - t0)
    return {"first_s": first, "steady_s": statistics.median(ts), "steady_min_s": min(ts)}


def peak_bytes():
    st = jax.devices()[0].memory_stats() or {}
    return st.get("peak_bytes_in_use")


def hlo_summary(fn, *args):
    txt = jax.jit(fn).lower(*args).compile().as_text()
    return {"fusion": txt.count(" fusion("), "while": txt.count(" while("),
            "custom_call": txt.count("custom-call("), "lines": txt.count("\n")}, txt


def systems():
    from jaxpbsa.openmm_io import load_canonical
    d = load_canonical(root=ROOT)
    xyz, q, r = np.asarray(d["positions_A"]), np.asarray(d["charge"]), np.asarray(d["radii"])
    lig = np.asarray(d["ligand_idx"])
    yield "s4_complex_h0.5", xyz, q, r, 0.5, 20.0       # 生产 C/R 网格
    yield "s4_ligand_h0.25", xyz[lig], q[lig], r[lig], 0.25, 8.0   # 生产配体紧盒
    yield "ion_h0.5", np.array([[0.13, 0.07, 0.21]]), np.array([1.0]), np.array([2.0]), 0.5, 15.0


def profile_system(name, xyz, q_np, r_np, h, padding, precond, hlo_dir):
    dt = jaxpbsa.dtype()
    grid = make_grid(xyz[None], h, padding=padding)
    p = PBParams(precond=precond)
    st = make_statics(grid, r_np, p)
    coords, q, radii = (jnp.asarray(a, dt) for a in (xyz, q_np, r_np))
    k2 = debye_kappa2(p.ionic_strength_M, p.eps_out, p.temperature_K)
    S, fns = {}, {}

    def stage(key, fn, *args):
        S[key] = measure(jax.jit(fn), *args)
        S[key]["peak_bytes_after"] = peak_bytes()
        fns[key] = (fn, args)

    stage("charges_to_b", lambda c, qq: source_term(assign_density(c, qq, grid), grid), coords, q)
    stage("surface_maps", lambda c, rr: build_maps(c, rr, grid, p.eps_in, p.eps_out, p.probe_radius,
                                                   p.ion_radius, k2, smooth_offsets=st.smooth_offsets,
                                                   raster_offsets=st.raster_offsets,
                                                   probe_offsets=st.probe_offsets,
                                                   ion_offsets=st.ion_offsets), coords, radii)
    prob_s, maps = jax.jit(lambda c, qq, rr: assemble_solvent(c, qq, rr, st, p))(coords, q, radii)
    if st.use_mg:
        stage("mg_build_levels", lambda m: build_levels(m["eps_x"], m["eps_y"], m["eps_z"],
                                                        m["kbar2"], grid.h, min_n=p.mg_min_n), maps)
    a_ion = jnp.max(jnp.linalg.norm(coords - st.center, axis=1)) + p.ion_radius
    stage("outer_boundary_dh", lambda qq, a: dh_boundary_values(st.shell_xyz, st.center, qq.sum(),
                                                                p.eps_out, st.kappa, a), q, a_ion)
    stage("reference_boundary_coulomb",
          lambda c, qq: coulomb_boundary_values(st.shell_xyz, c, qq, p.eps_in,
                                                atom_block=p.boundary_atom_block), coords, q)
    cfg_s = solvent_config(st, p)
    stage(f"solvent_pde_{'mg' if st.use_mg else 'jacobi'}_pcg",
          lambda pr: solve_state(pr, grid, cfg_s), prob_s)
    sol_s = jax.jit(lambda pr: solve_state(pr, grid, cfg_s))(prob_s)
    prob_r = jax.jit(lambda c, qq, b: assemble_reference(c, qq, b, maps, st, p))(coords, q, prob_s.b)
    cfg_r = reference_config(st, p)
    stage("reference_pde_dst", lambda pr: solve_state(pr, grid, cfg_r), prob_r)
    sol_r = jax.jit(lambda pr: solve_state(pr, grid, cfg_r))(prob_r)
    stage("energy_reduction", lambda us, ur, c, qq: reaction_energy_kcal(us, ur, c, qq, grid),
          sol_s.u, sol_r.u, coords, q)
    frame = make_frame_solver(grid, r_np, p).jitted
    S["full_frame"] = measure(frame, coords, q, radii)
    S["full_frame"]["peak_bytes_after"] = peak_bytes()
    out = frame(coords, q, radii)

    staged = {k: v for k, v in S.items() if k != "full_frame"}
    top = sorted(staged, key=lambda k: staged[k]["steady_s"], reverse=True)[:3]
    hlo = {}
    for k in top:
        fn, args = fns[k]
        summary, txt = hlo_summary(fn, *args)
        hlo[k] = summary
        with open(os.path.join(hlo_dir, f"{name}_{precond}_{k}.hlo.txt"), "w") as f:
            f.write(txt)
    total_staged = sum(v["steady_s"] for v in staged.values())
    return {"system": name, "precond_param": precond, "use_mg": bool(st.use_mg),
            "grid_shape": list(grid.shape), "h": grid.h, "n_nodes": int(np.prod(grid.shape)),
            "n_atoms": int(len(q_np)), "dtype": str(dt.__name__ if hasattr(dt, "__name__") else dt),
            "iters_solvent": int(sol_s.iters), "converged_solvent": bool(sol_s.converged),
            "frame_converged": bool(out["converged"]), "frame_g_pb": float(out["g_pb"]),
            "stages": S, "staged_sum_steady_s": total_staged,
            "share_of_staged_sum": {k: v["steady_s"] / total_staged for k, v in staged.items()},
            "top3_hlo": hlo}


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else \
        os.path.join(ROOT, "experiments", "2026-12-03_jaxpbsa2_profile")
    mode = sys.argv[sys.argv.index("--precond") + 1] if "--precond" in sys.argv else "both"
    preconds = ["mg", "jacobi"] if mode == "both" else [mode]
    hlo_dir = os.path.join(out_dir, "hlo")
    os.makedirs(hlo_dir, exist_ok=True)
    d = jax.devices()[0]
    report = {"device": getattr(d, "device_kind", str(d)), "backend": jax.default_backend(),
              "jax": jax.__version__, "dtype": str(jaxpbsa.dtype()), "results": []}
    for name, xyz, q, r, h, pad in systems():
        for pc in preconds:
            res = profile_system(name, xyz, q, r, h, pad, pc, hlo_dir)
            report["results"].append(res)
            print(json.dumps({k: res[k] for k in ("system", "precond_param", "grid_shape",
                                                   "iters_solvent", "staged_sum_steady_s")}),
                  flush=True)
            with open(os.path.join(out_dir, "report.json"), "w") as f:  # 每完成一项就落盘
                json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
