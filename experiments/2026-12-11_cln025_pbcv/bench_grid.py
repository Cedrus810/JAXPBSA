#!/usr/bin/env python3
"""PB-CV 提速：不同网格下 U_RF 值 + 梯度的单次耗时，以及 CV 保真度（183，2026-12-11）。

用户 2026-12-11 原话："pb偏执 好慢啊。。。（"。
帧：native / extended 各取 50 帧（每 20 ps 一帧，来自 md/*/chunk_*.npy）。
参考 = 现行网格（h 0.5 Å，立方，padding 22 Å → 161³）。每个候选网格报告：
  形状、节点数、值+梯度稳态耗时（中位数，fp32）、仅值耗时、
  与参考 U_RF 的 Pearson、两态最小间隔/态内 SD（分离度）、梯度与参考梯度的相对差（中位数）。
候选网格一律按全部 100 帧中最大的半跨度 + padding 定尺，保证伸展帧也在网格内。

    python bench_grid.py --out bench/grid.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
import cln025 as C  # noqa: E402
from jaxpbsa.functional.focus import make_single_grid_energy  # noqa: E402
from jaxpbsa.pb.grid import GridSpec  # noqa: E402
from jaxpbsa.pb.single_state import SolveConfig  # noqa: E402

sys.path.insert(0, str(HERE.parent / "2026-12-11_folded_pb_research"))
from pbcv import MODEL, KJ  # noqa: E402


def frames(start, n=50):
    X = np.concatenate([np.load(f) for f in sorted((HERE / "md" / start).glob("chunk_*.npy"))])
    return X[:: len(X) // n][:n]


def build(h, half, rmax, tol, n=None):
    if n is None:
        n = int(np.ceil(2 * half / h)) + 1
        n += (n + 1) % 2  # odd
    origin = tuple([-0.5 * (n - 1) * h] * 3)
    g = GridSpec(origin, (n, n, n), h)
    E = make_single_grid_energy(MODEL, g, rmax, SolveConfig(tol=tol, max_iter=20000, use_mg=True), with_info=True)
    return g, E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--mg-sizes", action="store_true", help="MG 友好边长 (2^k·m+1) 的候选")
    a = ap.parse_args()
    prm, crd, sysm, npep = C.load_system("native")
    q, rad, dq, ca = C.peptide_params(prm, sysm, npep)
    Xn, Xe = frames("native"), frames("extended")
    X = np.concatenate([Xn, Xe])
    lab = np.array([0] * len(Xn) + [1] * len(Xe))
    Xc = X - X.mean(1, keepdims=True)
    max_half = float(np.abs(Xc).max())
    qj, rj = jnp.asarray(q, jnp.float32), jnp.asarray(rad, jnp.float32)
    cands = [("ref h0.50 pad22 (current)", 0.5, None), ("h0.50 pad8", 0.5, 8.0), ("h0.50 pad5", 0.5, 5.0),
             ("h0.75 pad8", 0.75, 8.0), ("h1.00 pad8", 1.0, 8.0), ("h1.00 pad5", 1.0, 5.0)]
    if a.mg_sizes:
        cands = [("ref h0.50 pad22 (current)", 0.5, None), ("h0.50 n97", 0.5, 97), ("h0.50 n129", 0.5, 129),
                 ("h0.75 n65", 0.75, 65), ("h1.00 n49", 1.0, 49), ("h1.00 n65", 1.0, 65)]
    res = {"max_half_extent_A": max_half, "n_frames": [len(Xn), len(Xe)], "device": str(jax.devices()[0]), "rows": []}
    ref_u = ref_g = None
    for name, h, pad in cands:
        if pad is None:
            # current: PBCV cubic grid from the native start with padding 22
            from pbcv import PBCV
            import openmm.unit as u
            ref = np.asarray(crd.positions.value_in_unit(u.angstrom))[:npep]
            cv = PBCV(ref, q, rad, dq, padding=22.0, cubic=True, dtype=jnp.float32, tol=1e-5)
            g = cv.grid
            E = make_single_grid_energy(MODEL, g, float(rad.max()), SolveConfig(tol=1e-5, max_iter=20000, use_mg=True),
                                        with_info=True)
            cen = jnp.asarray(cv.center, jnp.float32)
        else:
            if a.mg_sizes:
                g, E = build(h, None, float(rad.max()), 1e-5, n=int(pad))
                if 0.5 * (g.shape[0] - 1) * h < max_half + 3.0:
                    print(json.dumps({"name": name, "skipped": "grid too small for frames"}), flush=True)
                    continue
            else:
                g, E = build(h, max_half + pad, float(rad.max()), 1e-5)
            cen = jnp.zeros(3, jnp.float32)

        def f(x, E=E, cen=cen):
            e, info = E(x - jnp.mean(x, 0) + cen, qj, rj)
            return e * KJ, info
        vg = jax.jit(jax.value_and_grad(f, has_aux=True))
        v = jax.jit(f)
        us, gs, st = [], [], []
        t0 = time.perf_counter()
        jax.block_until_ready(vg(jnp.asarray(X[0], jnp.float32)))
        compile_s = time.perf_counter() - t0
        tv, tg = [], []
        for x in X:
            xj = jnp.asarray(x, jnp.float32)
            t = time.perf_counter()
            (e, info), gr = jax.block_until_ready(vg(xj))
            tg.append(time.perf_counter() - t)
            us.append(float(e))
            gs.append(np.asarray(gr))
            st.append(int(info["coarse_solvent"]["status"]))
        for x in X[:20]:
            xj = jnp.asarray(x, jnp.float32)
            jax.block_until_ready(v(xj))
            t = time.perf_counter()
            jax.block_until_ready(v(xj))
            tv.append(time.perf_counter() - t)
        us, gs = np.array(us), np.array(gs)
        if ref_u is None:
            ref_u, ref_g = us, gs
        sd = max(us[lab == 0].std(), us[lab == 1].std())
        gap = us[lab == 0].min() - us[lab == 1].max()
        grel = np.median(np.linalg.norm((gs - ref_g).reshape(len(X), -1), axis=1) /
                         np.linalg.norm(ref_g.reshape(len(X), -1), axis=1))
        row = dict(name=name, h=h, shape=list(g.shape), nodes=int(np.prod(g.shape)), compile_s=compile_s,
                   value_grad_ms=1000 * float(np.median(tg)), value_only_ms=1000 * float(np.median(tv)),
                   pearson_vs_ref=float(np.corrcoef(us, ref_u)[0, 1]),
                   mean_shift_vs_ref_kJ=[float((us - ref_u)[lab == k].mean()) for k in (0, 1)],
                   state_means_kJ=[float(us[lab == k].mean()) for k in (0, 1)], max_state_sd_kJ=float(sd),
                   gap_over_sd=float(gap / sd), grad_rel_diff_median=float(grel), bad_status=int(sum(s != 0 for s in st)))
        res["rows"].append(row)
        print(json.dumps(row), flush=True)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
