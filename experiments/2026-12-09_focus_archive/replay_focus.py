"""focusing 结果的重放：只读归档里的输入（不读项目轨迹、不读 load_canonical），重算若干相位并与正式结果逐项比较。

归档布局（make_archive_focus.py 生成）：
  src/jaxpbsa/                 运行时的 jaxpbsa 源码快照（含 functional/focus.py）
  inputs/s4_complex.pqr        S4 复合物（PQR，坐标精度 1e-6 Å）
  inputs/s4_complex_direction.npy   位移方向（配体行非零）
  inputs/a6_18frames.npz       a6 18 帧坐标（Å）、电荷、半径、受体/配体下标
  inputs/a6_frames.json        选帧与 Asp189/配体 N 下标
  outputs/...                  正式结果 JSON

    python replay_focus.py s4 --archive DIR --hf 0.25 --hc 0.5 --phases 2 --ref outputs/.../hf0.25.json --out X.json
    python replay_focus.py a6 --archive DIR --replica rep01 --phases 1 --ref outputs/.../a6_focus.json --out X.json

口径与正式脚本相同（s4_focus.py、a6_focus.py）：模型、细盒规则、相位种子、导数算法（jvp of jvp）。
"""
import argparse
import json
import os
import sys
import time

import numpy as np


def directional(jax, jnp, E, c, q, r, d):
    def g(s):
        return E(c + s * d, q, r)

    def dg(s):
        e, d1, info = jax.jvp(g, (s,), (jnp.ones_like(s),), has_aux=True)
        return (e, d1), info

    s0 = jnp.zeros((), c.dtype)
    (e, d1), (_, d2), info = jax.jvp(dg, (s0,), (jnp.ones_like(s0),), has_aux=True)
    return e, d1, d2, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=("s4", "a6"))
    ap.add_argument("--archive", required=True)
    ap.add_argument("--hf", type=float, default=0.125)
    ap.add_argument("--hc", type=float, default=0.5)
    ap.add_argument("--phases", type=int, default=1)
    ap.add_argument("--replica", default="rep01")
    ap.add_argument("--ref", required=True, help="正式结果 JSON（相对 --archive）")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    A = os.path.abspath(a.archive)
    sys.path.insert(0, os.path.join(A, "src"))
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    import jaxpbsa
    from jaxpbsa.functional.focus import atoms_near_box, make_focus_energy
    from jaxpbsa.functional.model import LinearSalt, PBModel
    from jaxpbsa.pb.grid import GridSpec, make_grid
    from jaxpbsa.pb.single_state import SolveConfig
    assert jaxpbsa.__file__.startswith(A), jaxpbsa.__file__
    model = PBModel(eps_in=1.0, eps_out=78.54, swin=0.3, electrolyte=LinearSalt(0.15), ion_radius=2.0, boundary="sdh")
    cfg = SolveConfig(tol=1e-10, max_iter=20000, use_mg=True)
    ref = json.load(open(os.path.join(A, a.ref)))
    out = {"argv": sys.argv, "jaxpbsa_file": jaxpbsa.__file__, "device": str(jax.devices()[0]), "rows": []}
    KJ = 4.184
    if a.case == "s4":
        from jaxpbsa.formats.pqr import read_pqr
        m = read_pqr(os.path.join(A, "inputs/s4_complex.pqr"))
        pos, q, rad = (np.asarray(x, float) for x in (m.coords, m.charges, m.radii))
        d = np.load(os.path.join(A, "inputs/s4_complex_direction.npy"))
        lig = np.nonzero(np.abs(d).sum(1) > 0)[0]
        lc = 0.5 * (pos[lig].min(0) + pos[lig].max(0))
        fbox = (40.0, 24.0, 30.0)
        n = [int(round(L / a.hf)) + 1 for L in fbox]
        fine = GridSpec(tuple(float(lc[i] - 0.5 * (n[i] - 1) * a.hf) for i in range(3)), tuple(n), a.hf)
        g = make_grid(pos[None], a.hc, padding=20.0)
        coarse = GridSpec(tuple(g.origin), tuple(g.shape), g.h)
        rmax = float(rad.max())
        cutoff = rmax + model.ion_radius + model.swin + 2 * a.hf
        shifts = np.random.default_rng(1).uniform(0.0, 0.625, size=(8, 3))
        idx = np.unique(np.concatenate([atoms_near_box(pos + s, fine, cutoff + 0.625) for s in shifts]))
        E = make_focus_energy(model, coarse, fine, rmax, cfg, idx, with_info=True)
        f = jax.jit(lambda c: directional(jax, jnp, E, c, jnp.asarray(q), jnp.asarray(rad), jnp.asarray(d)))
        out["same_grid_as_ref"] = (list(fine.shape) == ref["fine"]["shape"] and list(coarse.shape) == ref["coarse"]["shape"])
        for k in range(a.phases):
            t0 = time.time()
            e, d1, d2, _ = jax.block_until_ready(f(jnp.asarray(pos + shifts[k])))
            rr = ref["rows"][k]
            row = {"phase": k, "seconds": time.time() - t0, "dE_kJ": float(e) * KJ, "slope": float(d1) * KJ,
                   "curvature": float(d2) * KJ, "ref": {x: rr[x] for x in ("dE_kJ", "slope", "curvature")}}
            row["abs_diff"] = {x: abs(row[x] - rr[x]) for x in ("dE_kJ", "slope", "curvature")}
            out["rows"].append(row)
            print(row, flush=True)
    else:
        z = np.load(os.path.join(A, "inputs/a6_18frames.npz"))
        info = json.load(open(os.path.join(A, "inputs/a6_frames.json")))
        q, rad, lig = z["charges"], z["radii_A"], z["ligand_idx"]
        reps = [i for i, fr in enumerate(info["frames"]) if fr["representative"]]
        span = np.max([z["coords_A"][i][lig].max(0) - z["coords_A"][i][lig].min(0) for i in reps], axis=0)
        n = [int(np.ceil((s + 2 * 5.0) / a.hf)) + 1 for s in span]
        i = next(i for i in reps if info["frames"][i]["replica"] == a.replica)
        pos = z["coords_A"][i]
        od = pos[info["asp_od_idx"]]
        ln = np.asarray(info["ligand_N_idx"])
        kN = ln[np.argmin(np.linalg.norm(pos[ln][:, None] - od[None], axis=-1).min(1))]
        v = pos[info["asp_cg_idx"]] - pos[kN]
        d_lig = np.broadcast_to(v / np.linalg.norm(v), (len(lig), 3)).copy()
        lc = 0.5 * (pos[lig].min(0) + pos[lig].max(0))
        fine = GridSpec(tuple(float(lc[j] - 0.5 * (n[j] - 1) * a.hf) for j in range(3)), tuple(n), a.hf)
        rmax = float(rad.max())
        cutoff = rmax + model.ion_radius + model.swin + 2 * a.hf + 0.5
        shifts = np.random.default_rng(2).uniform(0.0, 1.0, size=(8, 3)) * 0.5
        dC = np.zeros_like(pos)
        dC[lig] = d_lig
        fns = {}
        for name, sel, dvec in (("C", np.arange(len(q)), dC), ("L", lig, d_lig)):
            g = make_grid(pos[sel][None], a.hc, padding=20.0)
            coarse = GridSpec(tuple(g.origin), tuple(g.shape), g.h)
            idx = np.unique(np.concatenate([atoms_near_box(pos[sel] + s, fine, cutoff) for s in shifts]))
            E = make_focus_energy(model, coarse, fine, rmax, cfg, idx, with_info=True)
            qs, rs, dv = jnp.asarray(q[sel]), jnp.asarray(rad[sel]), jnp.asarray(dvec)
            fns[name] = (sel, jax.jit(lambda c, E=E, qs=qs, rs=rs, dv=dv: directional(jax, jnp, E, c, qs, rs, dv)))
        refrows = {(r["replica"], r["phase"]): r for r in ref["rows"]}
        for k in range(a.phases):
            row = {"replica": a.replica, "phase": k}
            for name, (sel, f) in fns.items():
                e, d1, d2, _ = jax.block_until_ready(f(jnp.asarray(pos[sel] + shifts[k])))
                row[name] = {"slope": float(d1) * KJ, "curvature": float(d2) * KJ}
            row["slope_rf"] = row["C"]["slope"] - row["L"]["slope"]
            row["curv_rf"] = row["C"]["curvature"] - row["L"]["curvature"]
            rr = refrows[(a.replica, k)]
            row["ref"] = {"slope_rf": rr["slope_rf"], "curv_rf": rr["curv_rf"]}
            row["abs_diff"] = {x: abs(row[x] - rr[x]) for x in ("slope_rf", "curv_rf")}
            out["rows"].append(row)
            print(row, flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
