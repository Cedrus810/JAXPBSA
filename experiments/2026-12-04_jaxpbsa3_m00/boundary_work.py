#!/usr/bin/env python
"""3.0 M00：冻结问题集上变分驻值 J* 与 ½ρᵀu·h³ 的差（细化稿 §2.3）。

只做后处理：读 2.0 冻结问题（experiments/2026-12-03_jaxpbsa2_frozen_problems）里的
fp32 离散场与 fp64 参考解 u_ref，numpy fp64 计算，不求解。

离散泛函（细化稿 §2.2，线性，c = h³/(4π l_B,vac)）：
    J(u) = c·[ Σ_int b·u − ½ Σ_faces ε_f (Δu)²/h² − ½ Σ_int κ̄² u² ]
只对内点驻值。连接两个壳层节点的面与 v 无关，记为常数项 S_shell，单独报告：
    J_min：只含至少一端是内点的面；J_all = J_min − ½c·S_shell。
½ρᵀu·h³ = ½c·Σ_all b·u（2.0 的单态能量口径，spl0 三线性下等于 ½Σqᵢu(rᵢ)）。
"""
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from jaxpbsa.constants import BJERRUM_VAC, KT_TO_KCAL  # noqa: E402

FROZEN = os.path.join(ROOT, "experiments", "2026-12-03_jaxpbsa2_frozen_problems")
OUT = os.path.dirname(os.path.abspath(__file__))


def interior_mask(shape):
    m = np.ones(shape, bool)
    m[0], m[-1] = False, False
    m[:, 0], m[:, -1] = False, False
    m[:, :, 0], m[:, :, -1] = False, False
    return m


def apply_a(u, ex, ey, ez, k2, h):
    h2 = h * h
    fx = ex * (u[1:] - u[:-1])
    fy = ey * (u[:, 1:] - u[:, :-1])
    fz = ez * (u[:, :, 1:] - u[:, :, :-1])
    au = np.zeros_like(u)
    au[1:-1] -= (fx[1:] - fx[:-1]) / h2
    au[:, 1:-1] -= (fy[:, 1:] - fy[:, :-1]) / h2
    au[:, :, 1:-1] -= (fz[:, :, 1:] - fz[:, :, :-1]) / h2
    return au + k2 * u


def one(path):
    d = np.load(path)
    f64 = lambda k: np.asarray(d[k], np.float64)
    b, ex, ey, ez, k2, ubc, u = (f64(k) for k in ("b", "eps_x", "eps_y", "eps_z", "kbar2", "u_bc", "u_ref"))
    h = float(d["h"])
    m = interior_mask(u.shape)
    c = h ** 3 / (4.0 * math.pi * BJERRUM_VAC)

    # 参考解的内点真残差（确认离散定义与 2.0 算子一致）
    r = (b - apply_a(u, ex, ey, ez, k2, h)) * m
    relres = float(np.linalg.norm(r) / np.linalg.norm(b * m))

    s_int = s_shell = 0.0
    for ax, e in enumerate((ex, ey, ez)):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[ax], sl1[ax] = slice(None, -1), slice(1, None)
        du = u[tuple(sl1)] - u[tuple(sl0)]
        w = e * du * du / (h * h)
        touch = m[tuple(sl0)] | m[tuple(sl1)]
        s_int += float(w[touch].sum())
        s_shell += float(w[~touch].sum())
    ion = float((k2 * u * u)[m].sum())
    src_int = float((b * u)[m].sum())
    src_all = float((b * u).sum())

    j_min = c * (src_int - 0.5 * s_int - 0.5 * ion)
    j_all = j_min - 0.5 * c * s_shell
    half_qu = 0.5 * c * src_all
    g = ubc * ~m
    return {
        "case": os.path.basename(path)[:-4],
        "grid": list(u.shape), "h": h,
        "q_net": float(np.sum(d["q"])),
        "max_abs_shell_u": float(np.abs(g).max()),
        "relres_ref_recomputed": relres,
        "half_rho_u_kcal": half_qu * KT_TO_KCAL,
        "J_min_kcal": j_min * KT_TO_KCAL,
        "J_all_kcal": j_all * KT_TO_KCAL,
        "J_min_minus_half_kcal": (j_min - half_qu) * KT_TO_KCAL,
        "J_all_minus_half_kcal": (j_all - half_qu) * KT_TO_KCAL,
        "rel_J_min_minus_half": (j_min - half_qu) / abs(half_qu) if half_qu else None,
        "b_on_shell_nonzero": bool(np.any(b[~m] != 0)),
    }


def main():
    man = json.load(open(os.path.join(FROZEN, "manifest.json")))
    rows = []
    for case in man["cases"]:
        row = one(os.path.join(ROOT, case["file"]))
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    json.dump(rows, open(os.path.join(OUT, "boundary_work.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
