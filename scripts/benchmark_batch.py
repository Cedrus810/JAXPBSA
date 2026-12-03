#!/usr/bin/env python
"""CPU fp64 smoke benchmark for the Task 3.9 batch entry."""
import json
import os
import statistics

import jax.numpy as jnp
import numpy as np

from jaxpbsa.pb import PBParams, make_grid, solve_potential, solve_potential_batch
from jaxpbsa.pb.batch import _SOLVER_CACHE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "experiments", "2026-12-02_jaxpbsa2_batch")


def case(shift):
    c = np.array([[0.21, -0.13, 0.05], [1.9, 0.4, -0.3]], dtype=np.float64) + shift
    return c, np.array([0.7, -0.4]), np.array([1.8, 1.6])


def main():
    os.makedirs(OUT, exist_ok=True)
    params = PBParams(eps_in=1.0, eps_out=78.54, ionic_strength_M=0.0,
                      swin=0.0, tol=1e-10, max_iter=5000)
    cases = [case(np.zeros(3)), case(np.array([0.13, 0.17, -0.11])),
             case(np.array([-0.07, 0.19, 0.05]))]
    coords, charges, radii = [x[0] for x in cases], [x[1] for x in cases], [x[2] for x in cases]
    _SOLVER_CACHE.clear()
    cold = solve_potential_batch(coords, charges, radii, 0.5, params, padding=8.0,
                                 boundary="dh_netcharge", dtype=jnp.float64)
    warm_times = []
    warm_compiles = []
    for _ in range(3):
        warm = solve_potential_batch(coords, charges, radii, 0.5, params, padding=8.0,
                                     boundary="dh_netcharge", dtype=jnp.float64)
        warm_times.append(warm[0]["seconds_per_frame"])
        warm_compiles.append(warm[0]["compile_count"])
    checks = []
    for got, (c, q, r) in zip(cold, cases):
        single = solve_potential(jnp.asarray(c), jnp.asarray(q), jnp.asarray(r),
                                 make_grid(c, 0.5, padding=8.0), params,
                                 boundary="dh_netcharge")
        us = np.asarray(single["u"])
        peak = float(np.max(np.abs(us)))
        checks.append({
            # 平移到公共原点只改变舍入 (壳层按 fp32 计算), 报告差值, 不作门槛
            "u_max_rel_to_peak": float(np.max(np.abs(got["u"] - us)) / peak),
            "atom_potential_max_rel_to_peak": float(np.max(np.abs(
                got["atom_potential"] - np.asarray(single["atom_potential"]))) / peak),
            "iters_equal": bool(got["iters"] == single["iters"]),
            "energy_rel_diff": float(abs(got["energy_kT"] - float(single["energy_kT"]))
                                     / abs(float(single["energy_kT"]))),
        })
    report = {
        "device": "cpu", "dtype": "float64", "grid_shape": list(cold[0]["u"].shape),
        "molecules": len(cases), "origins": len({tuple(x["grid_origin"]) for x in cold}),
        "cold": {"compile_count": cold[0]["compile_count"],
                 "seconds_per_frame": cold[0]["seconds_per_frame"]},
        "warm": {"compile_counts": warm_compiles,
                 "seconds_per_frame": warm_times,
                 "median_seconds_per_frame": statistics.median(warm_times)},
        "checks_vs_individual": checks,
    }
    with open(os.path.join(OUT, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
