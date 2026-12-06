"""APBS `write lap/edens/ndens/qdens/smol/sspl/vdw/ivdw` (2.0 Phase 4.4, 计划
docs/superpowers/plans/2026-12-04-jaxpbsa-2-0-derived-fields.md)。

照快照 src/mg/vpmg.c:917-1170 `Vpmg_fillArray`、src/mg/vgrid.c `Vgrid_curvature`/`Vgrid_gradient`、
src/generic/vacc.c `Vacc_vdwAcc`/`Vacc_ivdwAcc`/`Vacc_molAcc`/`Vacc_fastMolAcc`/`Vacc_splineAccAtom`。
节点坐标 i·h + xmin, 距离² 按 C 的求和顺序 (dx² + dy²) + dz²。主机端 numpy fp64。

与附录 §4 文字的差别: `edens` 在源码中是 ε·|∇u|² (ε 由 molAcc 给出), 不是 −∇·ε∇φ; `lap` 是
(u_xx + u_yy + u_zz)/3 (Vgrid_curvature cflag=1 取平均)。以源码为准。
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from ..pb.grid import GridSpec
from .surface_mol import ref_sphere, ref_sphere_npts, sas_points

VSMALL = 1e-9
EXPMAX = 85.0  # vcap.h:72-77


def _block(grid: GridSpec, center, reach):
    """包含 center ± reach 的节点块 (多取一层, 判定由距离给)。返回切片与块内节点坐标。"""
    h = grid.h
    lo = [max(0, int(math.floor((center[d] - reach - grid.origin[d]) / h)) - 1) for d in range(3)]
    hi = [min(grid.shape[d] - 1, int(math.ceil((center[d] + reach - grid.origin[d]) / h)) + 1)
          for d in range(3)]
    if any(lo[d] > hi[d] for d in range(3)):
        return None, None
    ax = [np.arange(lo[d], hi[d] + 1) * h + grid.origin[d] for d in range(3)]  # i·h + xmin
    sl = tuple(slice(lo[d], hi[d] + 1) for d in range(3))
    return sl, ax


def _d2(ax, apos):
    dx = (ax[0] - apos[0]) ** 2
    dy = (ax[1] - apos[1]) ** 2
    dz = (ax[2] - apos[2]) ** 2
    return (dx[:, None, None] + dy[None, :, None]) + dz[None, None, :]


def vdw_acc(coords, radii, grid: GridSpec) -> np.ndarray:
    """Vacc_vdwAcc: 任一原子 d² < R² → 0, 否则 1。"""
    out = np.ones(grid.shape)
    for apos, R in zip(np.asarray(coords, float), np.asarray(radii, float)):
        sl, ax = _block(grid, apos, R)
        if sl is not None:
            out[sl][_d2(ax, apos) < R * R] = 0.0
    return out


def ivdw_acc(coords, radii, grid: GridSpec, radius: float) -> np.ndarray:
    """Vacc_ivdwAcc: 任一原子 d² < (R + radius)² → 0, 否则 1。"""
    out = np.ones(grid.shape)
    for apos, R in zip(np.asarray(coords, float), np.asarray(radii, float)):
        rr = R + radius
        sl, ax = _block(grid, apos, rr)
        if sl is not None:
            out[sl][_d2(ax, apos) < rr * rr] = 0.0
    return out


def mol_acc(coords, radii, grid: GridSpec, srad: float, sdens: float, irad: float) -> np.ndarray:
    """Vacc_molAcc(x, srad): ivdw(srad)=1 → 1; vdw=0 → 0; 否则距任一 SAS 点 d² < srad² → 1。
    SAS 点同 surface_mol (3.2 已与 APBS 逐面核对)。fastMolAcc 只查 Vclist 所在格子的原子;
    这里查全部原子 (几何判据), 差异由对拍报告。"""
    c = np.asarray(coords, float)
    r = np.asarray(radii, float)
    out = ivdw_acc(c, r, grid, srad)
    vdw = vdw_acc(c, r, grid)
    out[vdw == 0.0] = 0.0
    todo = np.argwhere((out == 0.0) & (vdw == 1.0))
    if not len(todo) or not srad > 0:
        return out
    sas = sas_points(c, r, srad, ref_sphere(ref_sphere_npts(r, srad, irad, sdens)))
    if not sas.shape[0]:
        return out
    tree = cKDTree(sas)
    pts = np.stack([todo[:, d] * grid.h + grid.origin[d] for d in range(3)], axis=1)
    for k, cand in enumerate(tree.query_ball_point(pts, srad + 1e-6)):
        if not cand:
            continue
        s = sas[cand]
        d2 = ((pts[k, 0] - s[:, 0]) ** 2 + (pts[k, 1] - s[:, 1]) ** 2) + (pts[k, 2] - s[:, 2]) ** 2
        if np.any(d2 < srad * srad):
            out[tuple(todo[k])] = 1.0
    return out


def spline_acc(coords, radii, grid: GridSpec, swin: float) -> np.ndarray:
    """Vacc_splineAcc(x, swin, 0): 逐原子 Vacc_splineAccAtom 连乘 (按距离比较, VSMALL 容差);
    值 < VSMALL 后不再乘 (C 中提前返回)。"""
    out = np.ones(grid.shape)
    w = float(swin)
    w2i, w3i = 1.0 / (w * w), 1.0 / (w * w * w)
    for apos, R in zip(np.asarray(coords, float), np.asarray(radii, float)):
        if not R > 0.0:
            continue
        stot = R + w
        sctot = max(0.0, R - w)
        sl, ax = _block(grid, apos, stot)
        if sl is None:
            continue
        dist = np.sqrt(_d2(ax, apos))
        v = np.ones(dist.shape)
        inside = (dist < sctot) | (np.abs(dist - sctot) < VSMALL)
        outside = ~inside & ((dist > stot) | (np.abs(dist - stot) < VSMALL))
        band = ~inside & ~outside
        sm = dist[band] - R + w
        sm2 = sm * sm
        v[band] = 0.75 * sm2 * w2i - 0.25 * sm * sm2 * w3i
        v[inside] = 0.0
        sub = out[sl]
        live = sub >= VSMALL
        sub[live] = sub[live] * v[live]
    return out


def lap_field(u, grid: GridSpec) -> np.ndarray:
    """VDT_LAP: 内点 Vgrid_curvature(cflag=1) = (u_xx + u_yy + u_zz)/3, 壳层 0。"""
    u = np.asarray(u, float)
    h2 = grid.h * grid.h
    out = np.zeros(u.shape)
    c = u[1:-1, 1:-1, 1:-1]
    dxx = (u[2:, 1:-1, 1:-1] - 2 * c + u[:-2, 1:-1, 1:-1]) / h2
    dyy = (u[1:-1, 2:, 1:-1] - 2 * c + u[1:-1, :-2, 1:-1]) / h2
    dzz = (u[1:-1, 1:-1, 2:] - 2 * c + u[1:-1, 1:-1, :-2]) / h2
    out[1:-1, 1:-1, 1:-1] = (dxx + dyy + dzz) / 3.0
    return out


def _grad_axis(u, h, axis):
    """Vgrid_gradient 一个方向: 两侧都在网格内用中心差分, 否则单侧。"""
    u = np.moveaxis(u, axis, 0)
    g = np.empty_like(u)
    g[1:-1] = (u[2:] - u[:-2]) / (2 * h)
    g[0] = (u[1] - u[0]) / h
    g[-1] = (u[-1] - u[-2]) / h
    return np.moveaxis(g, 0, axis)


def edens_field(u, eps_node, grid: GridSpec) -> np.ndarray:
    """VDT_EDENS: ε·|∇u|², ε = ε_p + (ε_s − ε_p)·molAcc (由调用方给节点 ε)。"""
    u = np.asarray(u, float)
    g2 = sum(_grad_axis(u, grid.h, a) ** 2 for a in range(3))
    return np.asarray(eps_node, float) * g2


def ion_density_fields(u, access, ions, equation: str):
    """VDT_NDENS / VDT_QDENS: ivdw 可及 (access == 1) 的节点上 Σ c_l·g_l(u) 与 Σ c_l q_l·g_l(u);
    npbe: g = Vcap_exp(−q u) (±85 截断); lpbe: g = 1 − q u + ½ q² u²。单位 M。"""
    u = np.asarray(u, float)
    nd = np.zeros(u.shape)
    qd = np.zeros(u.shape)
    on = np.abs(np.asarray(access, float) - 1.0) < VSMALL
    for q, conc, _ in ions:
        if equation == "npbe":
            gl = np.exp(np.clip(-q * u, -EXPMAX, EXPMAX))
        else:
            gl = 1.0 - q * u + 0.5 * q * q * u * u
        nd = nd + np.where(on, conc * gl, 0.0)
        qd = qd + np.where(on, conc * q * gl, 0.0)
    return nd, qd
