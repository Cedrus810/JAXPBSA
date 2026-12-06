#!/usr/bin/env python
"""3.0 批量 energy+forces 的 GPU 显存与吞吐（总稿 §15.1/§15.2）：同一体系 B 个构象（亚格点随机平移）一次 vmap。

    python scripts/benchmark_v3_batch.py --system medium|large --batch 4 --dtype float32 --out X.json
每个 (体系, B) 单独进程，峰值显存才是这一批的。
"""
import argparse
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from jaxpbsa.engine import Engine, System, pb_model
from jaxpbsa.pb.single_state import SolveConfig

import importlib.util
spec = importlib.util.spec_from_file_location("bv3", os.path.join(os.path.dirname(__file__), "benchmark_v3.py"))
bv3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bv3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=("small", "medium", "large"))
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--dtype", default="float32", choices=("float32", "float64"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dt = jnp.float32 if a.dtype == "float32" else jnp.float64
    (name, (sysm, grid)), = bv3._systems({a.system}).items()
    eng = Engine(pb_model(1.0, 78.54, salt_molar=0.15, boundary="sdh"), grid, float(np.max(np.asarray(sysm.radii))),
                 SolveConfig(tol=1e-5 if a.dtype == "float32" else 1e-6, max_iter=20000, use_mg=True), dtype=dt)
    offs = np.random.default_rng(0).uniform(0, 1, (a.batch, 3)) * grid.spacing_nm
    pos = jnp.asarray(np.asarray(sysm.positions)[None] + offs[:, None, :], dt)
    rep = lambda x: jnp.broadcast_to(jnp.asarray(x), (a.batch,) + jnp.asarray(x).shape)  # noqa: E731
    sb = System(pos, rep(jnp.asarray(sysm.charges, dt)), rep(jnp.asarray(sysm.radii, dt)), rep(sysm.atom_mask))
    t0 = time.perf_counter()
    o = jax.block_until_ready(eng.energy_and_forces_batch(sb))
    cold = time.perf_counter() - t0
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        jax.block_until_ready(eng.energy_and_forces_batch(sb))
        ts.append(time.perf_counter() - t0)
    row = {"system": name, "batch": a.batch, "dtype": a.dtype, "grid": list(grid.shape), "cold_s": cold,
           "warm_median_s": float(np.median(ts)), "per_sample_ms": float(np.median(ts)) / a.batch * 1e3,
           "all_valid": bool(np.all(np.asarray(o["grad_valid"]))), "peak_bytes": bv3._peak(),
           "iterations_solvent": [int(x) for x in np.asarray(o["iterations"][0])], "device": str(jax.devices()[0])}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(row, open(a.out, "w"), indent=1)
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
