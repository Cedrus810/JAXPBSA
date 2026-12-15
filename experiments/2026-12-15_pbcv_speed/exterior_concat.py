#!/usr/bin/env python3
"""盒外场能：六个面拼成一次 jvp 求积 vs 现行逐面循环（2026-12-15）。

breakdown2.py：溶剂态（sdh）盒外场能值 + 梯度 3.5 ms，而 sdh 边界值本身只要 0.17 ms。现行 `Lowered.exterior_energy`
对 6 个面分别做 jvp 再求和。这里把 6 个面的点、权重、法向拼成一份，只做一次 jvp；数学上相同，只有求和顺序不同。
fp32（97³，CLN025）计时；fp64 下核对值与梯度对现行实现的相对差。

    python exterior_concat.py --out out
"""
from __future__ import annotations

import argparse
import json
import math
import platform

import numpy as np

import warm_start as W  # noqa: E402
import breakdown as B  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jaxpbsa.constants import BJERRUM_VAC  # noqa: E402


def exterior_concat(L, coords, q, radii):
    pts = jnp.concatenate([p for p, _, _ in L._faces]).astype(coords.dtype)
    w = jnp.concatenate([jnp.broadcast_to(jnp.asarray(ww), (p.shape[0],)) for p, ww, _ in L._faces]).astype(coords.dtype)
    nrm = jnp.concatenate([jnp.broadcast_to(jnp.asarray(n), p.shape) for p, _, n in L._faces]).astype(coords.dtype)
    g, dg = jax.jvp(lambda p: L.boundary_values(p, coords, q, radii), (pts,), (nrm,))
    return jnp.sum(w * (-g * L.model.eps_out * dg)) / (8.0 * math.pi * BJERRUM_VAC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    out = W.HERE / a.out
    X = np.load(out / "traj_A.npy")
    prm, crd, sysm, npep = W.C.load_system("native")
    q, rad, dq, ca = W.C.peptide_params(prm, sysm, npep)
    res = dict(host=platform.node(), device=str(jax.devices()[0]), faces=None, ms={}, fp64_check={})
    for dt in (jnp.float32, jnp.float64):
        fn, grid = W.make_fn(q, rad, dt)
        cen = jnp.asarray(np.asarray(grid.origin) + 0.5 * (np.asarray(grid.shape) - 1) * grid.h, dt)
        Ls = W.lower(W.pbcv.MODEL, grid, float(rad.max()))
        res["faces"] = [[int(p.shape[0]), str(np.shape(ww)), str(np.shape(n))] for p, ww, n in Ls._faces]
        qj, rj = jnp.asarray(q, dt), jnp.asarray(rad, dt)
        old = jax.jit(jax.value_and_grad(lambda xx: Ls.exterior_energy(xx, qj, rj)))
        new = jax.jit(jax.value_and_grad(lambda xx: exterior_concat(Ls, xx, qj, rj)))
        tag = "fp32" if dt == jnp.float32 else "fp64"
        x0 = jnp.asarray(X[0], dt)
        xp = x0 - jnp.mean(x0, 0) + cen
        res["ms"][f"{tag}_loop"] = B.timeit(old, xp)
        res["ms"][f"{tag}_concat"] = B.timeit(new, xp)
        dv, dg = [], []
        for xx in X[::30]:
            x = jnp.asarray(xx, dt)
            x = x - jnp.mean(x, 0) + cen
            (e0, g0), (e1, g1) = old(x), new(x)
            dv.append(abs(float(e1 - e0)) / abs(float(e0)))
            g0 = np.asarray(g0, np.float64)
            dg.append(float(np.linalg.norm(np.asarray(g1, np.float64) - g0) / np.linalg.norm(g0)))
        res["fp64_check" if tag == "fp64" else "fp32_check"] = dict(n=len(dv), rel_dE_max=max(dv), rel_dgrad_max=max(dg))
    print(json.dumps(res, indent=1), flush=True)
    (out / "exterior_concat.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
