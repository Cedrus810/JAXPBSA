"""APBS srfm spl2/spl4 构图 (计划 docs/superpowers/plans/2026-12-03-jaxpbsa-2-0-srfm-spline.md Task A)。

参考实现 `_c_reference` 逐行照抄快照 vpmg.c fillcoCoefSpline (4758-4986) /
fillcoCoefSpline4 (7259-7750) 的标量循环, 用来锁定向量化实现的每一个分支与舍入顺序。
"""
import math

import numpy as np
import pytest

from jaxpbsa.apbs.surface_spline import (VPMGSMALL, spline4_coeffs,
                                         spline_faces_access_apbs)
from jaxpbsa.pb.grid import GridSpec


def _c_reference(coords, radii, grid, pdie, sdie, swin, irad, ionstr, order):
    nx, ny, nz = grid.shape
    h = grid.h
    xmin = [float(o) for o in grid.origin]
    xmax = [xmin[d] + (grid.shape[d] - 1) * h for d in range(3)]
    kappa = np.ones(grid.shape)
    eps = [np.ones(grid.shape) for _ in range(3)]
    w2i = 1.0 / (swin * swin)
    w3i = 1.0 / (swin * swin * swin)

    def val2(dist, rad):
        sm = dist - rad + swin
        sm2 = sm * sm
        return 0.75 * sm2 * w2i - 0.25 * sm * sm2 * w3i

    def val4(c, sm, sm2):
        sm3 = sm2 * sm
        sm4 = sm3 * sm
        sm5 = sm4 * sm
        sm6 = sm5 * sm
        sm7 = sm6 * sm
        v = c[0] + c[1] * sm + c[2] * sm2 + c[3] * sm3 + c[4] * sm4 + c[5] * sm5 + c[6] * sm6 + c[7] * sm7
        return 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)

    for apos, arad in zip(coords, radii):
        c = spline4_coeffs(arad - swin, arad + swin)
        ic = spline4_coeffs(irad + arad - swin, irad + arad + swin)
        if any(apos[d] <= xmin[d] or apos[d] >= xmax[d] for d in range(3)):
            continue
        if not arad > VPMGSMALL:
            continue
        pos = [apos[d] - xmin[d] for d in range(3)]
        itot = irad + arad + swin
        itot2 = itot * itot
        ictot = max(0.0, irad + arad - swin)
        ictot2 = ictot * ictot
        stot = arad + swin
        stot2 = stot * stot
        sctot = max(0.0, arad - swin)
        sctot2 = sctot * sctot
        rtot = max(itot, stot)
        dx = rtot + 0.5 * h
        lo = [max(0, int(math.floor((pos[d] - dx) / h))) for d in range(3)]
        hi = [min(grid.shape[d] - 1, int(math.ceil((pos[d] + dx) / h))) for d in range(3)]
        for i in range(lo[0], hi[0] + 1):
            dx2 = (pos[0] - h * i) ** 2
            for j in range(lo[1], hi[1] + 1):
                dy2 = (pos[1] - h * j) ** 2
                for k in range(lo[2], hi[2] + 1):
                    dz2 = (pos[2] - k * h) ** 2
                    if kappa[i, j, k] > VPMGSMALL:
                        d2 = dz2 + dy2 + dx2
                        if d2 <= ictot2:
                            kappa[i, j, k] = 0.0
                        if ictot2 < d2 < itot2:
                            dist = math.sqrt(d2)
                            kappa[i, j, k] *= (val2(dist, arad + irad) if order == 2
                                               else val4(ic, dist, d2))
                    face_d2 = (dz2 + dy2 + (pos[0] - (i + 0.5) * h) ** 2,
                               dz2 + dx2 + (pos[1] - (j + 0.5) * h) ** 2,
                               dy2 + dx2 + (pos[2] - (k + 0.5) * h) ** 2)
                    for a in range(3):
                        if eps[a][i, j, k] > VPMGSMALL:
                            d2 = face_d2[a]
                            if d2 <= sctot2:
                                eps[a][i, j, k] = 0.0
                            if sctot2 < d2 < stot2:
                                dist = math.sqrt(d2)
                                if order == 2:
                                    v = val2(dist, arad)
                                else:  # epsz 用 dist2, epsx/epsy 用 VSQR(dist) (vpmg.c 照搬)
                                    v = val4(c, dist, d2 if a == 2 else dist * dist)
                                eps[a][i, j, k] *= v
    ionmask = 1.0 if ionstr > VPMGSMALL else 0.0
    return tuple((sdie - pdie) * e + pdie for e in eps) + (ionmask * kappa,)


def _grid():
    n, h = 17, 0.5
    return GridSpec(origin=(-0.5 * (n - 1) * h,) * 3, shape=(n, n, n), h=h)


def _atoms():
    coords = np.array([[0.13, 0.07, 0.21], [1.37, -0.41, 0.33], [-0.9, 0.8, -0.6],
                       [9.0, 0.0, 0.0],          # 盒外: 忽略
                       [0.5, 0.5, 0.5],          # 零半径: 忽略
                       [-3.9, 3.7, -3.95]])      # 贴近盒边: 搜索盒截断
    radii = np.array([1.6, 1.4, 1.2, 1.5, 0.0, 1.1])
    return coords, radii


@pytest.mark.parametrize("order", [2, 4])
@pytest.mark.parametrize("ionstr", [0.0, 0.15])
def test_matches_c_loop_exactly(order, ionstr):
    coords, radii = _atoms()
    g = _grid()
    got = spline_faces_access_apbs(coords, radii, g, 2.0, 78.54, 0.3, 2.0, ionstr, order)
    ref = _c_reference(coords, radii, g, 2.0, 78.54, 0.3, 2.0, ionstr, order)
    for a, b in zip(got, ref):
        assert a.shape == g.shape
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("order", [2, 4])
def test_single_atom_profile_endpoints(order):
    # 单原子沿 x 轴: d ≤ R−w 为 pdie, d ≥ R+w 为 sdie, 中间单调
    g = _grid()
    R, w = 1.6, 0.3
    dielx = spline_faces_access_apbs(np.array([[0.0, 0.0, 0.0]]), np.array([R]), g,
                                     1.0, 80.0, w, 0.0, 0.0, order)[0]
    c = g.shape[0] // 2
    xs = np.asarray(g.origin[0]) + (np.arange(g.shape[0]) + 0.5) * g.h
    prof = dielx[:, c, c]
    for x, v in zip(xs, prof):
        if abs(x) <= R - w:
            assert v == 1.0
        elif abs(x) >= R + w:
            assert v == 80.0
    right = prof[xs > 0]
    assert np.all(np.diff(right) >= 0)


def test_spline2_midpoint_is_half():
    # sm = w 时 0.75 − 0.25 = 0.5; 把面放在 d = R 上
    g = GridSpec(origin=(-4.0, -4.0, -4.0), shape=(17, 17, 17), h=0.5)
    R = 1.75   # x 面在 (i+0.5)h − 4 = 1.75 处 (i = 11)
    d = spline_faces_access_apbs(np.array([[0.0, 0.0, 0.0]]), np.array([R]), g,
                                 0.0, 1.0, 0.3, 0.0, 0.0, 2)[0]
    assert d[11, 8, 8] == pytest.approx(0.5, abs=1e-15)


def test_spline4_coeffs_smoothstep():
    b, e = 1.3, 1.9
    c = spline4_coeffs(b, e)
    p = np.polynomial.Polynomial(c)
    # 单项式基求值有抵消 (实测 p(e) − 1 = 3.8e-10), 容差取 64·ε·Σ|项| (舍入界), 不写死
    for k, want in ((0, (0.0, 1.0)), (1, (0.0, 0.0)), (2, (0.0, 0.0)), (3, (0.0, 0.0))):
        dp = p.deriv(k) if k else p
        for x, y in zip((b, e), want):
            scale = np.sum(np.abs(dp.coef) * np.abs(x) ** np.arange(len(dp.coef)))
            assert dp(x) == pytest.approx(y, abs=64 * np.finfo(float).eps * scale)


def test_vpmgsmall_skip():
    # 原子 0 把节点乘到 (0, 1e-12) 之间后, 原子 1 落在其内核 (应置 0) 也不再改动该节点
    g = GridSpec(origin=(-4.0, -4.0, -4.0), shape=(17, 17, 17), h=0.5)
    w = 0.3
    R0 = 2.0
    # 节点 (8,8,8) = 原点; 选原子 0 使原点处 sm 很小: d = R0 − w + sm
    sm = 2e-6   # value ≈ 0.75·sm²/w² ≈ 3.3e-11 > 1e-12; 两个这样的原子相乘 < 1e-12
    a0 = [R0 - w + sm, 0.0, 0.0]
    a1 = [-(R0 - w + sm), 0.0, 0.0]
    a2 = [0.0, 0.3, 0.0]  # 原点在原子 2 内核: 若未跳过会被置 0
    coords = np.array([a0, a1, a2])
    radii = np.array([R0, R0, 1.0])
    acc = spline_faces_access_apbs(coords, radii, g, 0.0, 1.0, w, 0.0, 0.15, 2)[3]
    v = acc[8, 8, 8]
    assert 0.0 < v < VPMGSMALL
