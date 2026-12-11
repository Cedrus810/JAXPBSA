"""P1：S4 复合物界面方向的斜率与曲率，3.0 可微 focusing（jaxpbsa/functional/focus.py），解析方向二阶导。

口径同 P0（experiments/2026-12-07_interface_focus/probe_focus.py）与 S4-4：
- S4 复合物（load_canonical），配体沿"受体几何中心 → 配体几何中心"整体平移（s 以 Å 计）；
- spl4 + spl4，w 0.3 Å，ε 1 / 78.54，0.15 M 线性盐，溶剂态 sdh、参考态库仑边界；
- 细盒 40 × 24 × 30 Å，中心 = 配体包围盒中心（实验室系固定）；粗层 = S4-4 的复合物网格（make_grid，padding 20 Å，h_c）；
- 相位：整个复合物刚体平移，[0, 0.625)³ Å 均匀，rng(1)，与 P0 同一组平移。
每个相位写一行，每行写完就落盘；重跑时跳过已有的相位（按相位续跑）。

    python s4_focus.py --hf 0.25 --hc 0.5 --phases 8 --out X.json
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
sys.path.insert(0, os.path.join(ROOT, "experiments/2026-12-06_paper_s4"))
from jaxpbsa.functional.focus import atoms_near_box, make_focus_energy, make_single_grid_energy  # noqa: E402
from jaxpbsa.functional.model import LinearSalt, PBModel  # noqa: E402
from jaxpbsa.pb.grid import GridSpec, make_grid  # noqa: E402
from jaxpbsa.pb.single_state import SolveConfig  # noqa: E402

KJ = 4.184


def peak():
    try:
        return jax.devices()[0].memory_stats().get("peak_bytes_in_use")
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", type=float, default=0.25)
    ap.add_argument("--hc", type=float, default=0.5)
    ap.add_argument("--single", action="store_true",
                    help="真正的单网格基线：make_single_grid_energy（同一能量定义，每态只解一次），网格 = make_grid(复合物, h_c, padding 20)；"
                         "用于成本（耗时、显存、OOM）对照。--uniform 是两层实现的退化形式（每态两次求解），只用于相位配对")
    ap.add_argument("--uniform", action="store_true",
                    help="均匀单网格基线：细层 = 粗层 = make_grid(复合物, h_c, padding 20)，全部原子；"
                         "make_focus_energy 此时与单网格 ½ρᵀΔu 逐位相同（tests/test_v3_focus.py）。同一组平移、同一导数算法")
    ap.add_argument("--fbox", type=float, nargs=3, default=(40.0, 24.0, 30.0))
    ap.add_argument("--margin", type=float, default=None,
                    help="给出时细盒 = 配体包围盒跨度 + 2·margin（覆盖 --fbox；默认 40×24×30 约等于 margin 5 Å）")
    ap.add_argument("--phases", type=int, default=8)
    ap.add_argument("--shift_max", type=float, default=0.625)
    ap.add_argument("--tol", type=float, default=1e-10)
    ap.add_argument("--block", type=int, default=32)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import s4_paper as S
    from jaxpbsa.openmm_io import load_canonical
    pos, q, rad, d = S.frame("complex")
    lig = np.asarray(load_canonical(root=ROOT)["ligand_idx"])
    lc = 0.5 * (pos[lig].min(0) + pos[lig].max(0))
    if a.margin is not None:
        a.fbox = [float(x) + 2 * a.margin for x in (pos[lig].max(0) - pos[lig].min(0))]
    n = [int(round(L / a.hf)) + 1 for L in a.fbox]
    fine = GridSpec(tuple(float(lc[i] - 0.5 * (n[i] - 1) * a.hf) for i in range(3)), tuple(n), a.hf)
    gc = make_grid(pos[None], a.hc, padding=20.0)
    coarse = GridSpec(tuple(gc.origin), tuple(gc.shape), gc.h)
    model = PBModel(eps_in=1.0, eps_out=78.54, swin=0.3, electrolyte=LinearSalt(0.15), ion_radius=2.0, boundary="sdh")
    cfg = SolveConfig(tol=a.tol, max_iter=20000, use_mg=True)
    rmax = float(rad.max())
    cutoff = rmax + model.ion_radius + model.swin + 2 * a.hf
    rng = np.random.default_rng(1)
    shifts = rng.uniform(0.0, a.shift_max, size=(a.phases, 3))
    # 细层原子子集按所有相位的并集选（静态），保证各相位用同一套编译图
    idx = np.unique(np.concatenate([atoms_near_box(pos + s, fine, cutoff + a.shift_max) for s in shifts]))
    if a.uniform:
        fine, idx = coarse, np.arange(len(q))
    if a.single:
        fine, idx = coarse, np.arange(len(q))
        E = make_single_grid_energy(model, coarse, rmax, cfg, with_info=True)
    else:
        E = make_focus_energy(model, coarse, fine, rmax, cfg, idx, block=a.block, with_info=True)

    qj, rj, dj = jnp.asarray(q), jnp.asarray(rad), jnp.asarray(d)

    def run(c):
        # 同 directional_derivatives（jvp of jvp），用 has_aux 顺带取出求解状态，不额外求解
        def g(s):
            return E(c + s * dj, qj, rj)

        def dg(s):
            e, d1, info = jax.jvp(g, (s,), (jnp.ones_like(s),), has_aux=True)
            return (e, d1), info

        s0 = jnp.zeros((), c.dtype)
        (e, d1), (_, d2), info = jax.jvp(dg, (s0,), (jnp.ones_like(s0),), has_aux=True)
        return e, d1, d2, info

    f = jax.jit(run)
    res = {"argv": sys.argv, "host": platform.node(), "device": str(jax.devices()[0]), "jax": jax.__version__,
           "fine": {"origin": list(fine.origin), "shape": list(fine.shape), "h": fine.h},
           "coarse": {"origin": list(coarse.origin), "shape": list(coarse.shape), "h": coarse.h},
           "n_fine_atoms": int(len(idx)), "cutoff_A": cutoff, "tol": a.tol, "rows": []}
    if os.path.exists(a.out):
        old = json.load(open(a.out))
        if old.get("fine") == res["fine"] and old.get("coarse") == res["coarse"]:
            res["rows"] = old["rows"]
    t_all = time.time()
    for k, sft in enumerate(shifts):
        if k < len(res["rows"]):
            continue
        t0 = time.time()
        e, d1, d2, info = jax.block_until_ready(f(jnp.asarray(pos + sft)))
        row = {"phase": k, "shift_A": sft.tolist(), "dE_kJ": float(e) * KJ, "slope": float(d1) * KJ,
               "curvature": float(d2) * KJ, "seconds": time.time() - t0, "peak_bytes": peak(),
               "n_inside": int(info["n_inside"]),
               "solves": {kk: {"status": int(v["status"]), "relres": float(v["relres"]), "iters": int(v["iters"])}
                          for kk, v in info.items() if isinstance(v, dict)}}
        res["rows"].append(row)
        print(row, flush=True)
        json.dump(res, open(a.out + ".tmp", "w"), indent=1)
        os.replace(a.out + ".tmp", a.out)
    if len(res["rows"]) > 1:
        for key in ("dE_kJ", "slope", "curvature"):
            v = np.array([r[key] for r in res["rows"]])
            res.setdefault("summary", {})[key] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)),
                                                  "min": float(v.min()), "max": float(v.max())}
    res["wall_s_this_run"] = time.time() - t_all
    json.dump(res, open(a.out + ".tmp", "w"), indent=1)
    os.replace(a.out + ".tmp", a.out)


if __name__ == "__main__":
    main()
