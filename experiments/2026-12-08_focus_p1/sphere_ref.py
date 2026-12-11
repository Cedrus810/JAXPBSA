"""参考误差 × 成本（对面意见第 2 项）：平滑介电球 + 偏心点电荷，一维精确参考的斜率与曲率，对比均匀网格与 focusing。

体系（与 M05 / Kirkwood 一维参考同一几何）：中性球原子 R = 2 Å 在 c，点电荷 q = +1（半径 0）在 c + s0·u，s0 = 1 Å。
模型：spl4 电荷 + spl4 表面，w = 0.3 Å，ε_in 1 / ε_out 78.54，无盐（一维参考无盐），溶剂 sdh、参考库仑边界。
方向：**移动球**（介电界面随之移动，同蛋白界面的情形），电荷不动：球心沿 −u 平移 t，s = s0 + t。
  参考：E(s) = ½ k q² Σ_n c_n s^{2n} / ε_in（jaxpbsa.diagnostics.radial），dE/dt = E′(s0)，d²E/dt² = E″(s0)，逐项解析求导。
3D：make_focus_energy（ΔE = ½ρᵀΔu，spl4）；均匀 = 细层即粗层（make_grid(padding 20)）；focusing = 粗层 h_c 0.5 + 细盒 L³ 以球心为中心。
导数：jvp of jvp（解析方向导数）。相位：整体刚体平移 [0, 0.5)³，rng(3)，8 个。每个配置单独进程，记耗时与峰值显存；OOM 也记。

    python sphere_ref.py reference --out ref.json
    python sphere_ref.py run --mode uniform --h 0.25 --out X.json
    python sphere_ref.py run --mode focus --hf 0.125 --out X.json
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np

ROOT = "/home/ruigengji/JAXPBSA"
sys.path.insert(0, ROOT)
R, S0, W, Q = 2.0, 1.0, 0.3, 1.0
U = np.array([1.0, 0.0, 0.0])
C0 = np.array([0.0, 0.0, 0.0])
KJ = 4.184


def reference():
    from jaxpbsa.constants import COULOMB_K
    from jaxpbsa.diagnostics.radial import beta_over_alpha
    c = [beta_over_alpha(n, R, W, 1.0, 78.54) for n in range(60)]
    k = 0.5 * COULOMB_K * Q * Q
    e = k * sum(cn * S0 ** (2 * n) for n, cn in enumerate(c))
    d1 = k * sum(cn * 2 * n * S0 ** (2 * n - 1) for n, cn in enumerate(c) if n > 0)
    d2 = k * sum(cn * 2 * n * (2 * n - 1) * S0 ** (2 * n - 2) for n, cn in enumerate(c) if n > 0)
    tail = abs(c[-1] * S0 ** 118 / c[0])
    return {"E_kJ": e * KJ, "slope": d1 * KJ, "curvature": d2 * KJ, "last_term_rel": tail,
            "units": "kJ/mol, kJ/mol/Å, kJ/mol/Å²；t = 球心沿 −u 的位移（s = s0 + t）"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=("reference", "run"))
    ap.add_argument("--mode", choices=("uniform", "single", "focus"), default="uniform",
                    help="uniform = 两层实现的退化形式（细层 = 粗层，每态两次求解）；single = make_single_grid_energy（每态一次，成本基线）")
    ap.add_argument("--h", type=float, default=0.5, help="均匀网格 h；focusing 时为粗层 h_c")
    ap.add_argument("--hf", type=float, default=0.125)
    ap.add_argument("--fbox", type=float, default=12.0)
    ap.add_argument("--phases", type=int, default=8)
    ap.add_argument("--tol", type=float, default=1e-10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.task == "reference":
        json.dump(reference(), open(a.out, "w"), indent=1)
        print(open(a.out).read())
        return
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    from jaxpbsa.functional.focus import make_focus_energy, make_single_grid_energy
    from jaxpbsa.functional.model import PBModel
    from jaxpbsa.pb.grid import GridSpec, make_grid
    from jaxpbsa.pb.single_state import SolveConfig
    pos = np.stack([C0, C0 + S0 * U])
    q = np.array([0.0, Q])
    rad = np.array([R, 0.0])
    d = np.stack([-U, np.zeros(3)])
    model = PBModel(eps_in=1.0, eps_out=78.54, swin=W, electrolyte=None, ion_radius=2.0, boundary="sdh")
    cfg = SolveConfig(tol=a.tol, max_iter=20000, use_mg=True)
    g = make_grid(pos[None], a.h, padding=20.0)
    coarse = GridSpec(tuple(g.origin), tuple(g.shape), g.h)
    if a.mode in ("uniform", "single"):
        fine = coarse
    else:
        n = int(round(a.fbox / a.hf)) + 1
        fine = GridSpec(tuple(float(C0[i] - 0.5 * (n - 1) * a.hf) for i in range(3)), (n, n, n), a.hf)
    if a.mode == "single":
        E = make_single_grid_energy(model, coarse, R, cfg, with_info=True)
    else:
        E = make_focus_energy(model, coarse, fine, R, cfg, np.arange(2), with_info=True)
    dj = jnp.asarray(d)

    def run(c):
        def gg(s):
            return E(c + s * dj, jnp.asarray(q), jnp.asarray(rad))

        def dg(s):
            e, d1, info = jax.jvp(gg, (s,), (jnp.ones_like(s),), has_aux=True)
            return (e, d1), info

        s0 = jnp.zeros((), c.dtype)
        (e, d1), (_, d2), info = jax.jvp(dg, (s0,), (jnp.ones_like(s0),), has_aux=True)
        return e, d1, d2, info

    f = jax.jit(run)
    shifts = np.random.default_rng(3).uniform(0.0, 0.5, size=(a.phases, 3))
    res = {"argv": sys.argv, "host": platform.node(), "device": str(jax.devices()[0]), "mode": a.mode,
           "coarse": {"shape": list(coarse.shape), "h": coarse.h},
           "fine": {"shape": list(fine.shape), "h": fine.h, "origin": list(fine.origin)},
           "n_points": int(np.prod(coarse.shape) + (0 if a.mode in ("uniform", "single") else np.prod(fine.shape))),
           "rows": []}
    t_all = time.time()
    try:
        for k, sft in enumerate(shifts):
            t0 = time.time()
            e, d1, d2, info = jax.block_until_ready(f(jnp.asarray(pos + sft)))
            res["rows"].append({"phase": k, "shift_A": sft.tolist(), "E_kJ": float(e) * KJ, "slope": float(d1) * KJ,
                                "curvature": float(d2) * KJ, "seconds": time.time() - t0,
                                "status": {kk: int(v["status"]) for kk, v in info.items() if isinstance(v, dict)}})
            print(res["rows"][-1], flush=True)
    except Exception as ex:  # OOM 等：记下，作为成本数据
        res["error"] = f"{type(ex).__name__}: {str(ex)[:400]}"
        print(res["error"], flush=True)
    try:
        res["peak_bytes"] = jax.devices()[0].memory_stats().get("peak_bytes_in_use")
    except Exception:
        res["peak_bytes"] = None
    res["wall_s"] = time.time() - t_all
    if len(res["rows"]) > 1:
        res["steady_s_per_eval"] = float(np.median([r["seconds"] for r in res["rows"][1:]]))
        for key in ("E_kJ", "slope", "curvature"):
            v = np.array([r[key] for r in res["rows"]])
            res.setdefault("summary", {})[key] = {"mean": float(v.mean()), "std": float(v.std(ddof=1))}
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
