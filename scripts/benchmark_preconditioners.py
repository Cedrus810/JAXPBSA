#!/usr/bin/env python
"""Benchmark replaceable preconditioners on the frozen Phase 4.3 problems."""
import argparse
import json
import os
import statistics
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np

import jaxpbsa
from jaxpbsa.pb import (PBProblem, make_chebyshev_preconditioner,
                        make_dst_preconditioner)
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.multigrid import build_levels, make_preconditioner
from jaxpbsa.pb.operator import apply_operator, interior_mask, jacobi_diagonal
from jaxpbsa.pb.solver import pcg_solve

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PROBLEMS = os.path.join(ROOT, "experiments", "2026-12-03_jaxpbsa2_frozen_problems")
DEFAULT_OUT = os.path.join(ROOT, "experiments", "2026-12-03_jaxpbsa2_preconditioners")


def load_problem(path):
    z = np.load(path)
    grid = GridSpec(origin=tuple(float(v) for v in z["origin"]),
                    shape=tuple(int(v) for v in z["shape"]), h=float(z["h"]))
    problem = PBProblem(*(jnp.asarray(z[k], dtype=jnp.float32)
                          for k in ("b", "eps_x", "eps_y", "eps_z", "kbar2", "u_bc")))
    return grid, problem, jnp.asarray(z["u_ref"], dtype=jnp.float64)


def build_preconditioner(kind, grid, problem):
    ex, ey, ez, k2 = problem.eps_x, problem.eps_y, problem.eps_z, problem.kbar2
    if kind == "jacobi":
        return None
    if kind == "mg":
        return make_preconditioner(build_levels(ex, ey, ez, k2, grid.h), coarse="dense")
    if kind == "chebyshev":
        return make_chebyshev_preconditioner(build_levels(ex, ey, ez, k2, grid.h),
                                             degree=4, alpha=2.5, coarse_degree=20)
    if kind == "dst":
        return make_dst_preconditioner(ex, ey, ez, k2, grid.h)
    raise ValueError(kind)


def benchmark_case(path, methods, tol, reps):
    grid, problem, u_ref = load_problem(path)
    mask = interior_mask(grid)
    diag = jacobi_diagonal(problem.eps_x, problem.eps_y, problem.eps_z,
                           problem.kbar2, grid.h)
    apply_a = lambda u: apply_operator(u, problem.eps_x, problem.eps_y,
                                       problem.eps_z, problem.kbar2, grid.h)
    u0 = jnp.where(mask, jnp.zeros_like(problem.b), problem.u_bc)
    rows = []
    for kind in methods:
        t0 = time.perf_counter()
        pre = build_preconditioner(kind, grid, problem)
        setup_s = time.perf_counter() - t0
        solve = jax.jit(lambda b, u0: pcg_solve(apply_a, b, u0, diag, mask,
                                                precond=pre, tol=tol, max_iter=5000))
        t0 = time.perf_counter()
        u, it, rr, ok = solve(problem.b, u0)
        jax.block_until_ready(u)
        first_s = time.perf_counter() - t0
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            u, it, rr, ok = solve(problem.b, u0)
            jax.block_until_ready(u)
            times.append(time.perf_counter() - t0)
        err = u.astype(jnp.float64) - u_ref
        rel_l2 = float(jnp.sqrt(jnp.sum(err * err)) / jnp.sqrt(jnp.sum(u_ref * u_ref)))
        max_abs = float(jnp.max(jnp.abs(err)))
        row = {"method": kind, "setup_s": setup_s, "first_s": first_s,
               "steady_median_s": statistics.median(times), "steady_min_s": min(times),
               "iters": int(it), "relres": float(rr), "converged": bool(ok),
               "rel_l2_error_vs_ref": rel_l2, "max_abs_error_vs_ref": max_abs,
               "peak_bytes": (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use")}
        rows.append(row)
        print(os.path.basename(path), json.dumps(row), flush=True)
    return {"name": os.path.splitext(os.path.basename(path))[0],
            "grid_shape": list(grid.shape), "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--problems", default=DEFAULT_PROBLEMS)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--methods", nargs="+", default=["jacobi", "mg", "chebyshev", "dst"])
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--filter", default="")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    jaxpbsa.set_precision(32)
    paths = sorted(os.path.join(args.problems, f) for f in os.listdir(args.problems)
                   if f.endswith(".npz") and args.filter in f)
    report = {"device": str(jax.devices()[0]), "dtype": "float32", "tol": args.tol,
              "reps": args.reps, "cases": []}
    for path in paths:
        report["cases"].append(benchmark_case(path, args.methods, args.tol, args.reps))
        with open(os.path.join(args.out, "report.json"), "w") as f:
            json.dump(report, f, indent=1)
    print("cases", len(report["cases"]), flush=True)


if __name__ == "__main__":
    main()
