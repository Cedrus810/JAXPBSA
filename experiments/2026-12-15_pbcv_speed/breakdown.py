#!/usr/bin/env python3
"""PB-CV 单次调用分段计时（2026-12-15）。warm_start.py 显示 MG-PCG 只有 7–8 次迭代、热启动只省 4–8%，
所以拆开看 15 ms 花在哪：场构建（溶剂态 / 参考态）、溶剂态求解、参考态 DST、能量 + 包络梯度全程、平滑 SASA 值与梯度。
设置同 warm_start.py（fp32，97³ h 0.5，tol 1e-5）。每段单独 jit，各重复 50 次取中位数（block_until_ready）。

    python breakdown.py --out out
"""
from __future__ import annotations

import argparse
import json
import platform
import time

import numpy as np

import warm_start as W  # noqa: E402  (sets env / sys.path / x64)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import pbsa_cv  # noqa: E402


def timeit(f, *args, n=50):
    jax.block_until_ready(f(*args))
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        jax.block_until_ready(f(*args))
        ts.append(time.perf_counter() - t)
    return 1e3 * float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    out = W.HERE / a.out
    X = np.load(out / "traj_A.npy")
    prm, crd, sysm, npep = W.C.load_system("native")
    q, rad, dq, ca = W.C.peptide_params(prm, sysm, npep)
    dt = jnp.float32
    fn, grid = W.make_fn(q, rad, dt)
    h, nn = 0.5, 97
    cen = jnp.asarray(np.asarray(grid.origin) + 0.5 * (np.asarray(grid.shape) - 1) * h, dt)
    cfg = W.SolveConfig(tol=1e-5, max_iter=20000, use_mg=True)
    Ls = W.lower(W.pbcv.MODEL, grid, float(rad.max()))
    Lr = W.lower(W.pbcv.MODEL.reference("coulomb"), grid, float(rad.max()))
    qj, rj = jnp.asarray(q, dt), jnp.asarray(rad, dt)
    x = jnp.asarray(X[0], dt)
    xp = x - jnp.mean(x, 0) + cen
    fs, fr = Ls.fields(xp, qj, rj), Lr.fields(xp, qj, rj)
    zeros = jnp.zeros(tuple(grid.shape), dt)
    sa_vg, _ = pbsa_cv.make_sa(rad, pbsa_cv.W_DEFAULT, dtype=jnp.float32)

    def grad_fields(xx):   # 场构建的 VJP 代价：对固定电势 u 的能量求坐标梯度
        f = Ls.fields(xx, qj, rj)
        return Ls.energy(jax.lax.stop_gradient(us), f)
    us = Ls.solve(fs, cfg).u
    res = dict(host=platform.node(), device=str(jax.devices()[0]), dtype="fp32", grid="97^3 h0.5", tol=1e-5, ms={})
    ms = res["ms"]
    ms["total_value_and_grad"] = timeit(fn, x, zeros)
    ms["fields_solvent"] = timeit(jax.jit(lambda xx: Ls.fields(xx, qj, rj)), xp)
    ms["fields_reference"] = timeit(jax.jit(lambda xx: Lr.fields(xx, qj, rj)), xp)
    ms["solve_solvent_pcg_mg"] = timeit(jax.jit(lambda f: Ls.solve(f, cfg).u), fs)
    ms["solve_reference_dst"] = timeit(jax.jit(lambda f: Lr.solve(f, cfg).u), fr)
    ms["grad_solvent_energy_wrt_coords_fixed_u"] = timeit(jax.jit(jax.grad(grad_fields)), xp)
    ms["exterior_energy_value_and_grad"] = timeit(
        jax.jit(jax.value_and_grad(lambda xx: Ls.exterior_energy(xx, qj, rj) - Lr.exterior_energy(xx, qj, rj))), xp)
    ms["smooth_sasa_value_and_grad"] = timeit(sa_vg, jnp.asarray(X[0], jnp.float64))
    print(json.dumps(res, indent=1), flush=True)
    (out / "breakdown.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
