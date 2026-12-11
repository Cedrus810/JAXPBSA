"""界面曲率前提检查：APBS 式 focusing（2.0 `pb/focus.py`，mg-auto，已对 APBS 对拍）能否压住复合物界面的网格伪曲率。

只用前向能量，不动 3.0 代码。体系与 S4-4 相同：S4 复合物（load_canonical），配体沿"受体几何中心 → 配体几何中心"整体平移，
spl4 电荷 + spl4 表面（swin 0.3 Å = w 0.03 nm），ε_in 1 / ε_out 78.54，0.15 M，第一层 sdh。
反应场能 ΔE = E(溶剂) − E(参考：sdie 1、无盐)，两态同网格。

每个相位：整个复合物刚体平移 shift（网格固定在实验室系），在 s = −δ, 0, +δ 三点算 ΔE，
    斜率 = (ΔE₊ − ΔE₋)/2δ，曲率 = (ΔE₊ − 2ΔE₀ + ΔE₋)/δ²（kJ/mol/Å、kJ/mol/Å²）。
相位 SD 全部来自网格（刚体平移不改变物理量）。

    python probe_focus.py extent
    python probe_focus.py run --mode auto --hf 0.25 --phases 8 --out X.json
    python probe_focus.py run --mode manual --h 0.5 --phases 8 --out X.json     # 单网格对照（= S4-4 的网格）

坐标经 PQR（精度 1e-6 Å）传给 run_input；δ 默认 0.02 Å，PQR 舍入带来的曲率噪声估计 ≲ 2 kJ/mol/Å²（见 README）。
"""
import argparse
import json
import math
import os
import platform
import sys
import tempfile
import time

import numpy as np

ROOT = "/home/ruigengji/JAXPBSA"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments/2026-12-06_paper_s4"))

KT_KJ = None  # 由 run_input 的 energy_kcal 换算


def load():
    import s4_paper as S
    from jaxpbsa.openmm_io import load_canonical
    pos, q, rad, d = S.frame("complex")
    lig = np.asarray(load_canonical(root=ROOT)["ligand_idx"])
    return pos, q, rad, d, lig


ELEC = """elec name {name}
    {method}
{gridlines}
    mol 1
    lpbe
{ions}    bcfl sdh
    pdie 1.0
    sdie {sdie}
    chgm spl4
    srfm spl4
    srad 1.4
    sdens 10.0
    swin 0.3
    temp 298.15
    calcenergy total
    calcforce no
end
"""


def apbs_in(gridlines, method):
    ions = "    ion charge 1 conc 0.15 radius 2.0\n    ion charge -1 conc 0.15 radius 2.0\n"
    return ("read\n    mol pqr mol.pqr\nend\n"
            + ELEC.format(name="solv", method=method, gridlines=gridlines, ions=ions, sdie=78.54)
            + ELEC.format(name="ref", method=method, gridlines=gridlines, ions="", sdie=1.0)
            + "quit\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=("extent", "run"))
    ap.add_argument("--mode", choices=("auto", "manual"), default="auto")
    ap.add_argument("--hf", type=float, default=0.25, help="最细层间距 Å；用二进制可精确表示的值（0.25、0.1875、0.125）")
    ap.add_argument("--fbox", type=float, nargs=3, default=(40.0, 24.0, 30.0),
                    help="最细层盒长 Å（配体 30.3×13.9×20.6 Å，每侧约 5 Å 余量）")
    ap.add_argument("--pad", type=float, default=20.0, help="最粗层每侧相对复合物包围盒的余量 Å（同 S4-4 的 padding）")
    ap.add_argument("--h", type=float, default=0.5, help="manual 单网格间距 Å")
    ap.add_argument("--phases", type=int, default=8)
    ap.add_argument("--shift_max", type=float, default=0.625, help="相位平移范围 [0, shift_max)³ Å，各配置共用")
    ap.add_argument("--delta", type=float, default=0.02)
    ap.add_argument("--tol", type=float, default=1e-11)
    ap.add_argument("--out")
    a = ap.parse_args()
    pos, q, rad, d, lig = load()
    lc = 0.5 * (pos[lig].min(0) + pos[lig].max(0))
    cc = 0.5 * (pos.min(0) + pos.max(0))
    if a.task == "extent":
        print("complex extent", (pos.max(0) - pos.min(0)).round(2), "center", cc.round(3))
        print("ligand extent", (pos[lig].max(0) - pos[lig].min(0)).round(2), "center", lc.round(3),
              "n", len(lig), "net q", round(float(q[lig].sum()), 4), "rmax", float(rad.max()))
        print("direction", d[lig][0].round(4))
        return
    if a.out and os.path.exists(a.out) and os.path.getsize(a.out) > 0:
        print("已有结果，跳过", a.out)
        return
    import jax
    jax.config.update("jax_enable_x64", True)
    from jaxpbsa.apbs.run import run_input
    from jaxpbsa.formats.pqr import write_pqr
    if a.mode == "auto":
        method = "mg-auto"
        n = [int(round(L / a.hf)) + 1 for L in a.fbox]
        fl = [a.hf * (k - 1) for k in n]
        ext = pos.max(0) - pos.min(0) + 2 * a.pad
        hc = max(float(ext[i]) / (n[i] - 1) for i in range(3))
        hc = math.ceil(hc * 64) / 64  # 1/64 Å 的整数倍：cglen 十进制与二进制都精确，三轴间距逐位相等（mg-auto 要求）
        cl = [hc * (k - 1) for k in n]
        f3 = lambda v: " ".join(f"{x:.6f}" for x in v)  # noqa: E731
        g = (f"    dime {n[0]} {n[1]} {n[2]}\n    cglen {f3(cl)}\n    fglen {f3(fl)}\n"
             f"    cgcent {f3(cc)}\n    fgcent {f3(lc)}")
        from jaxpbsa.pb.focus import focus_levels
        lv = focus_levels(cl, fl, cc, lc, n)
        desc = {"dime": n, "cglen": cl, "fglen": fl, "h_fine_A": a.hf, "h_coarse_A": hc,
                "levels": [{"origin": list(x.origin), "h": x.h} for x in lv]}
        print("levels", desc, flush=True)
    else:
        from jaxpbsa.pb.grid import make_grid
        gm = make_grid(pos[None], a.h, padding=20.0)
        center = np.asarray(gm.origin) + 0.5 * (np.asarray(gm.shape) - 1) * gm.h
        method = "mg-manual"
        g = (f"    dime {gm.shape[0]} {gm.shape[1]} {gm.shape[2]}\n    grid {a.h} {a.h} {a.h}\n"
             f"    gcent {center[0]:.6f} {center[1]:.6f} {center[2]:.6f}")
        desc = {"shape": list(gm.shape), "h_A": a.h}
    text = apbs_in(g, method)
    rng = np.random.default_rng(1)
    shifts = rng.uniform(0.0, a.shift_max, size=(a.phases, 3))
    res = {"argv": sys.argv, "host": platform.node(), "device": str(jax.devices()[0]), "jax": jax.__version__,
           "grid": desc, "delta_A": a.delta, "tol": a.tol, "apbs_in": text, "rows": []}
    work = tempfile.mkdtemp(prefix="probe_", dir=os.path.dirname(os.path.abspath(a.out)))
    open(os.path.join(work, "apbs.in"), "w").write(text)

    def dE(p):
        write_pqr(os.path.join(work, "mol.pqr"), p, q, rad)
        out = run_input(os.path.join(work, "apbs.in"), out_dir=work, precision=64, tol=a.tol)
        by = {r["name"]: r for r in out}
        kj = 4.184
        conv = {r["name"]: [bool(r["converged"]), int(r["iters"]), float(r["relres"])] for r in out}
        return (by["solv"]["energy_kcal"] - by["ref"]["energy_kcal"]) * kj, conv

    t0 = time.time()
    for sft in shifts:
        e, conv = {}, {}
        for s in (-a.delta, 0.0, a.delta):
            e[s], conv[str(s)] = dE(pos + sft + s * d)
        slope = (e[a.delta] - e[-a.delta]) / (2 * a.delta)
        curv = (e[a.delta] - 2 * e[0.0] + e[-a.delta]) / a.delta ** 2
        row = {"shift_A": sft.tolist(), "dE_kJ": e[0.0], "slope": slope, "curvature": curv,
               "levels_converged": conv, "elapsed_s": time.time() - t0}
        res["rows"].append(row)
        print(row, flush=True)
    for k in ("dE_kJ", "slope", "curvature"):
        v = np.array([r[k] for r in res["rows"]])
        res.setdefault("summary", {})[k] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else None,
                                            "min": float(v.min()), "max": float(v.max())}
    res["seconds"] = time.time() - t0
    json.dump(res, open(a.out, "w"), indent=1)
    for f in ("apbs.in", "mol.pqr"):
        os.remove(os.path.join(work, f))
    os.rmdir(work)


if __name__ == "__main__":
    main()
