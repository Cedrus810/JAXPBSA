"""a6 代表帧（6 帧）沿接近方向的反应场斜率与曲率：3.0 可微 focusing（h_f 0.125 Å、h_c 0.5 Å），8 个相位。

口径同 experiments/2026-12-06_paper_a6/a6_rf.py（a6-3/a6-4）：电荷、半径、受体/配体下标、接近方向（配体 N → Asp189 CG）、
模型（spl4 + spl4，w 0.3 Å，ε 1 / 78.54，0.15 M，溶剂 sdh、参考库仑边界）；相位 = 整个分子刚体平移 u·0.5 Å，u ~ rng(2)。
反应场项 = 复合物 − 配体（受体不动，配体刚体平移时受体项为常数）：斜率_rf = d_C − d_L，曲率_rf = c_C − c_L。
复合物与单独配体都用 focusing：粗层 make_grid(该体系, 0.5, padding 20)，细盒以配体包围盒中心为中心、
各边 = 6 帧配体最大跨度 + 2 × 5 Å（取 h_f 整数倍，各帧同形）。直接库仑项沿用 a6_rf.coulomb_direct。
每个相位写完即落盘，按 (帧, 相位) 续跑。

    python a6_focus.py --out a6_focus.json
"""
import argparse
import json
import os
import platform
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
ROOT = "/home/ruigengji/JAXPBSA"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments/2026-12-06_paper_a6"))
import a6_rf as A  # noqa: E402
from jaxpbsa.functional.focus import atoms_near_box, make_focus_energy  # noqa: E402
from jaxpbsa.functional.model import LinearSalt, PBModel  # noqa: E402
from jaxpbsa.pb.grid import GridSpec, make_grid  # noqa: E402
from jaxpbsa.pb.single_state import SolveConfig  # noqa: E402

KJ = 4.184
MODEL = PBModel(eps_in=1.0, eps_out=78.54, swin=0.3, electrolyte=LinearSalt(0.15), ion_radius=2.0, boundary="sdh")


def directional(E, c, q, r, d):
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
    ap.add_argument("--hf", type=float, default=0.125)
    ap.add_argument("--hc", type=float, default=0.5)
    ap.add_argument("--margin", type=float, default=5.0)
    ap.add_argument("--phases", type=int, default=8)
    ap.add_argument("--tol", type=float, default=1e-10)
    ap.add_argument("--frames", choices=("representative", "others", "all"), default="representative",
                    help="others = 18 帧中非代表帧的 12 帧（选帧稳健性）；细盒形状按 6 个代表帧的最大配体跨度定，各选项相同")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    info = json.load(open(os.path.join(ROOT, "experiments/2026-12-06_paper_a6/frames.json")))
    rep_frames = [f for f in info["frames"] if f["representative"]]
    frames = {"representative": rep_frames, "others": [f for f in info["frames"] if not f["representative"]],
              "all": info["frames"]}[a.frames]
    q, rad, rec, lig = A.params()
    pos_all = {(f["replica"], f["frame"]): A.coords(f["replica"], f["frame"]) for f in frames}
    pos_rep = {(f["replica"], f["frame"]): A.coords(f["replica"], f["frame"]) for f in rep_frames}
    span = np.max([p[lig].max(0) - p[lig].min(0) for p in pos_rep.values()], axis=0)
    span_sel = np.max([p[lig].max(0) - p[lig].min(0) for p in pos_all.values()], axis=0)
    n = [int(np.ceil((s + 2 * a.margin) / a.hf)) + 1 for s in span]
    cfg = SolveConfig(tol=a.tol, max_iter=20000, use_mg=True)
    rmax = float(rad.max())
    cutoff = rmax + MODEL.ion_radius + MODEL.swin + 2 * a.hf + 0.5
    rng = np.random.default_rng(2)
    shifts = rng.uniform(0.0, 1.0, size=(a.phases, 3)) * 0.5
    res = {"argv": sys.argv, "host": platform.node(), "device": str(jax.devices()[0]), "hf": a.hf, "hc": a.hc,
           "fine_shape": n, "ligand_span_A": span.tolist(), "ligand_span_selected_A": span_sel.tolist(),
           "margin_A": a.margin, "frames_option": a.frames, "tol": a.tol, "rows": []}
    if os.path.exists(a.out):
        res["rows"] = json.load(open(a.out))["rows"]
    done = {(r["replica"], r["frame"], r["phase"]) for r in res["rows"]}
    qj, rj = jnp.asarray(q), jnp.asarray(rad)
    for fr in frames:
        key = (fr["replica"], fr["frame"])
        pos = pos_all[key]
        if all((*key, k) in done for k in range(a.phases)):
            continue
        d_lig, kN = A.approach_direction(pos, lig, info)
        lc = 0.5 * (pos[lig].min(0) + pos[lig].max(0))
        fine = GridSpec(tuple(float(lc[i] - 0.5 * (n[i] - 1) * a.hf) for i in range(3)), tuple(n), a.hf)
        dC = np.zeros_like(pos)
        dC[lig] = d_lig
        fns = {}
        for name, sel, dvec in (("C", np.arange(len(q)), dC), ("L", lig, d_lig)):
            g = make_grid(pos[sel][None], a.hc, padding=20.0)
            coarse = GridSpec(tuple(g.origin), tuple(g.shape), g.h)
            idx = np.unique(np.concatenate([atoms_near_box(pos[sel] + s, fine, cutoff) for s in shifts]))
            E = make_focus_energy(MODEL, coarse, fine, rmax, cfg, idx, with_info=True)
            dv = jnp.asarray(dvec)
            fns[name] = (sel, jax.jit(lambda c, E=E, sel=sel, dv=dv: directional(E, c, qj[sel], rj[sel], dv)),
                         list(coarse.shape), int(len(idx)))
        coul = A.coulomb_direct(pos, q, rec, lig, d_lig)
        for k, sft in enumerate(shifts):
            if (*key, k) in done:
                continue
            row = {k2: fr[k2] for k2 in ("replica", "frame", "time_ps", "ligN_asp189_A", "contact_state")}
            row.update(phase=k, shift_A=sft.tolist(), approach_from_atom=kN, coulomb_direct=coul)
            for name, (sel, f, cshape, nfa) in fns.items():
                t0 = time.time()
                e, d1, d2, inf = jax.block_until_ready(f(jnp.asarray(pos[sel] + sft)))
                row[name] = {"dE_kJ": float(e) * KJ, "slope": float(d1) * KJ, "curvature": float(d2) * KJ,
                             "seconds": time.time() - t0, "coarse_shape": cshape, "n_fine_atoms": nfa,
                             "n_inside": int(inf["n_inside"]),
                             "status": {kk: int(v["status"]) for kk, v in inf.items() if isinstance(v, dict)}}
            row["slope_rf"] = row["C"]["slope"] - row["L"]["slope"]
            row["curv_rf"] = row["C"]["curvature"] - row["L"]["curvature"]
            try:
                row["peak_bytes"] = jax.devices()[0].memory_stats().get("peak_bytes_in_use")
            except Exception:
                row["peak_bytes"] = None
            res["rows"].append(row)
            print({k2: row[k2] for k2 in ("replica", "phase", "contact_state", "slope_rf", "curv_rf")},
                  "L curv", round(row["L"]["curvature"], 1), flush=True)
            json.dump(res, open(a.out + ".tmp", "w"), indent=1)
            os.replace(a.out + ".tmp", a.out)


if __name__ == "__main__":
    main()
