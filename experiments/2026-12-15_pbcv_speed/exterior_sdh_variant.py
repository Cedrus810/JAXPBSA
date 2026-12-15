#!/usr/bin/env python3
"""sdh 盒外场能慢在哪（2026-12-15）。exterior_concat.py：拼面只快 10%；fp64 122 ms，说明是算力而不是 kernel 数。
sdh 边界每点 O(1)，怀疑 `einsum("sa,ab,sb->s")`、`xr @ dip` 及其转置被 XLA 编成低效 dot。
这里把 `pb/boundary.sdh_boundary_values` 原样复刻为两版：A = 原式（对照），B = 四极项与偶极项改逐元素乘加；
分别做六面拼接的盒外场能值 + 梯度计时，并核对 B 对 A 的差（fp64）。

    python exterior_sdh_variant.py --out out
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
from jaxpbsa.pb.boundary import _multipole_tensor, apbs_solute_center_radius  # noqa: E402


def sdh(points, coords, q, radii, eps_p, eps_w, kappa, elementwise):
    center, size = apbs_solute_center_radius(coords, radii)
    d = coords - center
    charge = jnp.sum(q)
    dip = jnp.sum(d * q[:, None], axis=0)
    outer = d[:, :, None] * d[:, None, :] * q[:, None, None]
    tr = (outer[:, 0, 0] + outer[:, 1, 1] + outer[:, 2, 2]) / 3.0
    quad = jnp.sum(1.5 * (outer - tr[:, None, None] * jnp.eye(3, dtype=d.dtype)), axis=0) / 3.0
    xr = points - center
    dist = jnp.sqrt(jnp.sum(xr * xr, axis=1))
    t0, t1, t2 = _multipole_tensor(dist, kappa, eps_p, eps_w, size)
    if elementwise:
        x, y, z = xr[:, 0], xr[:, 1], xr[:, 2]
        dterm = x * dip[0] + y * dip[1] + z * dip[2]
        qterm = (x * x * quad[0, 0] + y * y * quad[1, 1] + z * z * quad[2, 2]
                 + 2.0 * (x * y * quad[0, 1] + x * z * quad[0, 2] + y * z * quad[1, 2]))
    else:
        dterm = xr @ dip
        qterm = jnp.einsum("sa,ab,sb->s", xr, quad, xr)
    lb = BJERRUM_VAC
    return lb * charge * t0 - lb * dterm * t1 + lb * qterm * t2


def exterior(L, coords, q, radii, elementwise):
    m = L.model
    kappa = float(np.sqrt(L.kappa2_phys)) if L.kappa2_phys > 0 else 0.0
    pts = jnp.concatenate([p for p, _, _ in L._faces]).astype(coords.dtype)
    w = jnp.concatenate([jnp.asarray(ww) for _, ww, _ in L._faces]).astype(coords.dtype)
    nrm = jnp.concatenate([jnp.broadcast_to(jnp.asarray(n), p.shape) for p, _, n in L._faces]).astype(coords.dtype)
    g, dg = jax.jvp(lambda p: sdh(p, coords, q, radii, m.eps_in, m.eps_out, kappa, elementwise), (pts,), (nrm,))
    return jnp.sum(w * (-g * m.eps_out * dg)) / (8.0 * math.pi * BJERRUM_VAC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    out = W.HERE / a.out
    X = np.load(out / "traj_A.npy")
    prm, crd, sysm, npep = W.C.load_system("native")
    q, rad, dq, ca = W.C.peptide_params(prm, sysm, npep)
    res = dict(host=platform.node(), device=str(jax.devices()[0]), ms={})
    for dt, tag in ((jnp.float32, "fp32"), (jnp.float64, "fp64")):
        fn, grid = W.make_fn(q, rad, dt)
        cen = jnp.asarray(np.asarray(grid.origin) + 0.5 * (np.asarray(grid.shape) - 1) * grid.h, dt)
        Ls = W.lower(W.pbcv.MODEL, grid, float(rad.max()))
        qj, rj = jnp.asarray(q, dt), jnp.asarray(rad, dt)
        lib = jax.jit(jax.value_and_grad(lambda xx: Ls.exterior_energy(xx, qj, rj)))
        fa = jax.jit(jax.value_and_grad(lambda xx: exterior(Ls, xx, qj, rj, False)))
        fb = jax.jit(jax.value_and_grad(lambda xx: exterior(Ls, xx, qj, rj, True)))
        x0 = jnp.asarray(X[0], dt)
        xp = x0 - jnp.mean(x0, 0) + cen
        for name, f in (("library", lib), ("A_einsum", fa), ("B_elementwise", fb)):
            res["ms"][f"{tag}_{name}"] = B.timeit(f, xp)
        dv, dg = [], []
        for xx in X[::30]:
            x = jnp.asarray(xx, dt)
            x = x - jnp.mean(x, 0) + cen
            (e0, g0), (e1, g1) = lib(x), fb(x)
            dv.append(abs(float(e1 - e0)) / abs(float(e0)))
            g0 = np.asarray(g0, np.float64)
            dg.append(float(np.linalg.norm(np.asarray(g1, np.float64) - g0) / np.linalg.norm(g0)))
        res[f"{tag}_B_vs_library"] = dict(n=len(dv), rel_dE_max=max(dv), rel_dgrad_max=max(dg))
    print(json.dumps(res, indent=1), flush=True)
    (out / "exterior_sdh_variant.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
