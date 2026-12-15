#!/usr/bin/env python3
"""breakdown.py 的细分（2026-12-15）：盒外场能拆成溶剂态（sdh）与参考态（库仑闭式导数）两项；平滑 SASA 的 fp32 耗时与对 fp64 的误差。

    python breakdown2.py --out out
"""
from __future__ import annotations

import argparse
import json
import platform

import numpy as np

import warm_start as W  # noqa: E402
import breakdown as B  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import pbsa_cv  # noqa: E402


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
    cen = jnp.asarray(np.asarray(grid.origin) + 0.5 * (np.asarray(grid.shape) - 1) * grid.h, dt)
    Ls = W.lower(W.pbcv.MODEL, grid, float(rad.max()))
    Lr = W.lower(W.pbcv.MODEL.reference("coulomb"), grid, float(rad.max()))
    qj, rj = jnp.asarray(q, dt), jnp.asarray(rad, dt)
    x = jnp.asarray(X[0], dt)
    xp = x - jnp.mean(x, 0) + cen
    res = dict(host=platform.node(), device=str(jax.devices()[0]), ms={}, dtypes={}, sasa={})
    ms = res["ms"]
    ext_s = jax.jit(jax.value_and_grad(lambda xx: Ls.exterior_energy(xx, qj, rj)))
    ext_r = jax.jit(jax.value_and_grad(lambda xx: Lr.exterior_energy(xx, qj, rj)))
    ms["exterior_solvent_sdh_value_and_grad"] = B.timeit(ext_s, xp)
    ms["exterior_reference_coulomb_value_and_grad"] = B.timeit(ext_r, xp)
    ms["boundary_solvent_sdh_values"] = B.timeit(jax.jit(lambda xx: Ls.boundary(xx, qj, rj)), xp)
    res["dtypes"]["exterior_solvent"] = str(ext_s(xp)[0].dtype)
    res["dtypes"]["exterior_reference"] = str(ext_r(xp)[0].dtype)
    res["dtypes"]["fields_solvent_eps_x"] = str(Ls.fields(xp, qj, rj).eps_x.dtype)
    f64, _ = pbsa_cv.make_sa(rad, pbsa_cv.W_DEFAULT, dtype=jnp.float64)
    f32, _ = pbsa_cv.make_sa(rad, pbsa_cv.W_DEFAULT, dtype=jnp.float32)
    ms["sasa_fp64_value_and_grad"] = B.timeit(f64, jnp.asarray(X[0], jnp.float64))
    ms["sasa_fp32_value_and_grad"] = B.timeit(f32, jnp.asarray(X[0], jnp.float32))
    res["dtypes"]["sasa_fp32_out"] = str(f32(jnp.asarray(X[0], jnp.float32))[0].dtype)
    dA, dG = [], []
    for xx in X[::30]:
        A64, g64 = f64(jnp.asarray(xx, jnp.float64))
        A32, g32 = f32(jnp.asarray(xx, jnp.float32))
        dA.append(abs(float(A32) - float(A64)))
        g64 = np.asarray(g64)
        dG.append(float(np.linalg.norm(np.asarray(g32, np.float64) - g64) / np.linalg.norm(g64)))
    gam = pbsa_cv.GAMMA_KJ
    res["sasa"] = dict(n_frames=len(dA), abs_dA_A2_max=max(dA), abs_dE_kJ_max=gam * max(dA), rel_dgrad_max=max(dG))
    print(json.dumps(res, indent=1), flush=True)
    (out / "breakdown2.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
