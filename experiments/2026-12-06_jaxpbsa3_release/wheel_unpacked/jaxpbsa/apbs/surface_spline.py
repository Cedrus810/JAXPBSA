"""APBS `srfm spl2` / `srfm spl4` 的面介电与离子可及图 (2.0 Phase 4.4, 计划
docs/superpowers/plans/2026-12-03-jaxpbsa-2-0-srfm-spline.md Task A)。

逐步复现快照 src/mg/vpmg.c fillcoCoefSpline (4758-4986) 与 fillcoCoefSpline4 (7259-7750):
数组初值全 1, 逐原子按输入顺序连乘单原子特征函数; 某点值已 ≤ VPMGSMALL 时跳过后续原子。
主机端 numpy fp64, 只用于 APBS 输入路径; 可微版本见 pb/surface_spline.py (Task B)。
距离² 的求和顺序、spl4 各数组 sm2 的取法都照 C 代码, 由 tests/test_apbs_surface_spline.py
对逐行照抄的标量循环逐元素相等锁定。
"""
from __future__ import annotations

import math

import numpy as np

from ..pb.grid import GridSpec

VPMGSMALL = 1e-12  # vhal.h:459


def spline4_coeffs(b: float, e: float) -> tuple:
    """fillcoCoefSpline4 的七次多项式系数 c0..c7 (vpmg.c 原式与运算顺序)。"""
    e2 = e * e
    e3 = e2 * e
    e4 = e3 * e
    e5 = e4 * e
    e6 = e5 * e
    e7 = e6 * e
    b2 = b * b
    b3 = b2 * b
    b4 = b3 * b
    b5 = b4 * b
    b6 = b5 * b
    b7 = b6 * b
    denom = (e7 - 7.0 * b * e6 + 21.0 * b2 * e5 - 35.0 * e4 * b3
             + 35.0 * e3 * b4 - 21.0 * b5 * e2 + 7.0 * e * b6 - b7)
    return (b4 * (35.0 * e3 - 21.0 * b * e2 + 7 * e * b2 - b3) / denom,
            -140.0 * b3 * e3 / denom,
            210.0 * e2 * b2 * (e + b) / denom,
            -140.0 * e * b * (e2 + 3.0 * b * e + b2) / denom,
            35.0 * (e3 + 9.0 * b * e2 + + 9.0 * e * b2 + b3) / denom,
            -84.0 * (e2 + 3.0 * b * e + b2) / denom,
            70.0 * (e + b) / denom,
            -20.0 / denom)


def _poly7(c, sm, sm2):
    sm3 = sm2 * sm
    sm4 = sm3 * sm
    sm5 = sm4 * sm
    sm6 = sm5 * sm
    sm7 = sm6 * sm
    v = (c[0] + c[1] * sm + c[2] * sm2 + c[3] * sm3
         + c[4] * sm4 + c[5] * sm5 + c[6] * sm6 + c[7] * sm7)
    return np.where(v > 1.0, 1.0, np.where(v < 0.0, 0.0, v))


def _update(sub, d2, inner2, outer2, value_fn):
    """对一个数组块执行 C 的三段判定: 只动 > VPMGSMALL 的点; d² ≤ inner² 置 0; 区间内乘 value。"""
    live = sub > VPMGSMALL
    zero = live & (d2 <= inner2)
    sub[zero] = 0.0
    band = live & (d2 > inner2) & (d2 < outer2)
    if band.any():
        sub[band] = sub[band] * value_fn(d2[band])


def spline_faces_access_apbs(coords, radii, grid: GridSpec, pdie, sdie, swin, irad,
                             ionic_strength, order: int):
    """返回 APBS 全布局 [nx,ny,nz] 的 (dielx, diely, dielz, 离子可及度)。order: 2 = spl2, 4 = spl4。"""
    if order not in (2, 4):
        raise ValueError(f"order 必须是 2 (spl2) 或 4 (spl4), 得到 {order!r}")
    c_all = np.asarray(coords, np.float64)
    r_all = np.asarray(radii, np.float64)
    h = float(grid.h)
    n = grid.shape
    xmin = [float(o) for o in grid.origin]
    xmax = [xmin[d] + (n[d] - 1) * h for d in range(3)]
    w = float(swin)
    w2i = 1.0 / (w * w)
    w3i = 1.0 / (w * w * w)
    irad = float(irad)
    kappa = np.ones(n)
    eps = [np.ones(n) for _ in range(3)]

    for apos, arad in zip(c_all, r_all):
        arad = float(arad)
        if any(apos[d] <= xmin[d] or apos[d] >= xmax[d] for d in range(3)):
            continue  # 盒外原子忽略 (vpmg.c "is off the mesh (ignoring)")
        if not arad > VPMGSMALL:
            continue
        pos = [float(apos[d]) - xmin[d] for d in range(3)]
        itot = irad + arad + w
        itot2 = itot * itot
        ictot = max(0.0, irad + arad - w)
        ictot2 = ictot * ictot
        stot = arad + w
        stot2 = stot * stot
        sctot = max(0.0, arad - w)
        sctot2 = sctot * sctot
        rtot = max(itot, stot)
        dd = rtot + 0.5 * h
        lo = [max(0, int(math.floor((pos[d] - dd) / h))) for d in range(3)]
        hi = [min(n[d] - 1, int(math.ceil((pos[d] + dd) / h))) for d in range(3)]
        if any(lo[d] > hi[d] for d in range(3)):
            continue
        ii, jj, kk = (np.arange(lo[d], hi[d] + 1, dtype=np.float64) for d in range(3))
        dx2 = ((pos[0] - h * ii) ** 2)[:, None, None]
        dy2 = ((pos[1] - h * jj) ** 2)[None, :, None]
        dz2 = ((pos[2] - kk * h) ** 2)[None, None, :]
        dxf2 = ((pos[0] - (ii + 0.5) * h) ** 2)[:, None, None]
        dyf2 = ((pos[1] - (jj + 0.5) * h) ** 2)[None, :, None]
        dzf2 = ((pos[2] - (kk + 0.5) * h) ** 2)[None, None, :]
        blk = (slice(lo[0], hi[0] + 1), slice(lo[1], hi[1] + 1), slice(lo[2], hi[2] + 1))

        if order == 2:
            def val(rad):
                def f(d2):
                    sm = np.sqrt(d2) - rad + w
                    sm2 = sm * sm
                    return 0.75 * sm2 * w2i - 0.25 * sm * sm2 * w3i
                return f
            v_ion, v_x, v_y, v_z = val(arad + irad), val(arad), val(arad), val(arad)
        else:
            c = spline4_coeffs(arad - w, arad + w)
            ic = spline4_coeffs(irad + arad - w, irad + arad + w)
            v_ion = lambda d2: _poly7(ic, np.sqrt(d2), d2)          # kappa: sm2 = dist2
            v_x = v_y = lambda d2: _poly7(c, np.sqrt(d2), np.sqrt(d2) * np.sqrt(d2))  # VSQR(sm)
            v_z = lambda d2: _poly7(c, np.sqrt(d2), d2)             # epsz: sm2 = dist2

        _update(kappa[blk], (dz2 + dy2) + dx2, ictot2, itot2, v_ion)
        _update(eps[0][blk], (dz2 + dy2) + dxf2, sctot2, stot2, v_x)
        _update(eps[1][blk], (dz2 + dx2) + dyf2, sctot2, stot2, v_y)
        _update(eps[2][blk], (dy2 + dx2) + dzf2, sctot2, stot2, v_z)

    ionmask = 1.0 if ionic_strength > VPMGSMALL else 0.0
    return tuple((float(sdie) - float(pdie)) * e + float(pdie) for e in eps) + (ionmask * kappa,)
