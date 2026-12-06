"""APBS `srfm mol` 的面介电与离子可及图 (2.0 Phase 3 Task 3.2)。

逐步复现快照 src/mg/vpmg.c fillcoCoefMolDielNoSmooth / fillcoCoefMolIon / markSphere 与
src/generic/vacc.c VaccSurf_refSphere / Vacc_atomSurf。主机端 numpy fp64: 只用于 APBS 输入路径,
不在 MM/PBSA 热路径上; JAXPBSA 自己的 binary SES (pb/surface.py) 不动。

VSMALL、VRINT 定义在 MALOC (不在 APBS 快照里), 这里按 MALOC 取 1e-9 与 floor(x+0.5)【未核实】;
VRINT 由参考球点数对 3.4.1 日志的测试间接核对。
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from ..pb.grid import GridSpec

VSMALL = 1e-9
MAX_SPLINE_WINDOW = 0.5  # vpbe.c:62


def _vrint(x: float) -> int:
    return int(math.floor(x + 0.5))


def ref_sphere(n: int) -> np.ndarray:
    ntheta = _vrint(math.sqrt(math.pi * n / 4.0))
    dtheta = math.pi / ntheta
    nphimax = 2 * ntheta
    pts = []
    for it in range(ntheta):
        th = dtheta * it
        st, ct = math.sin(th), math.cos(th)
        nphi = _vrint(st * nphimax)
        if nphi == 0:
            continue
        dphi = 2 * math.pi / nphi
        for ip in range(nphi):
            ph = dphi * ip
            pts.append((math.cos(ph) * st, math.sin(ph) * st, ct))
    return np.asarray(pts, dtype=np.float64)


def ref_sphere_npts(radii, srad: float, irad: float, sdens: float) -> int:
    clist_r = max(srad, irad) + MAX_SPLINE_WINDOW
    maxrad = float(np.max(radii)) + clist_r
    return int(math.ceil(4.0 * math.pi * maxrad * maxrad * sdens))


def sas_points(coords, radii, srad: float, ref: np.ndarray) -> np.ndarray:
    c = np.asarray(coords, np.float64)
    r = np.asarray(radii, np.float64)
    tree = cKDTree(c)
    reach = float(r.max()) + srad
    out = []
    for i in range(c.shape[0]):
        if r[i] < VSMALL:
            continue
        pts = c[i] + (r[i] + srad) * ref
        ok = np.ones(pts.shape[0], bool)
        for j in tree.query_ball_point(c[i], r[i] + srad + reach):
            if j == i:
                continue
            ok &= ((pts - c[j]) ** 2).sum(1) >= (r[j] + srad) ** 2
        out.append(pts[ok])
    return np.concatenate(out) if out else np.zeros((0, 3))


def _grid_min(grid: GridSpec, shift_axis: int | None) -> tuple:
    """APBS 的 xmin/ymin/zmin; 面网格在 shift_axis 上加 0.5h (vpmg.c 传入 (xmin+0.5*hx))。"""
    o = [float(v) for v in grid.origin]
    if shift_axis is not None:
        o[shift_axis] = o[shift_axis] + 0.5 * grid.h
    return tuple(o)


def _d2_block(pos, h, lo, hi):
    """markSphere 的距离²: 网格坐标系 pos = x − xmin, 每轴 (pos − h·i)², 求和顺序 (dz² + dy²) + dx²。
    与 C 代码同序, 恰在球面上的节点 (d² == r²) 判定与 APBS 一致。"""
    i, j, k = (np.arange(lo[d], hi[d] + 1, dtype=np.float64) for d in range(3))
    dx2 = (pos[0] - h * i) ** 2
    dy2 = (pos[1] - h * j) ** 2
    dz2 = (pos[2] - h * k) ** 2
    return (dz2[None, None, :] + dy2[None, :, None]) + dx2[:, None, None]


def _mark_spheres(arr, xmin, h, centers, rtots, value):
    """markSphere: 节点 d² ≤ rtot² 的设为 value。逐中心, 只算包围盒 (多取一层, 由 d² 判定)。"""
    n = arr.shape
    for p, rt in zip(centers, rtots):
        pos = [float(p[d]) - xmin[d] for d in range(3)]
        lo = [max(0, int(math.floor((pos[d] - rt) / h)) - 1) for d in range(3)]
        hi = [min(n[d] - 1, int(math.ceil((pos[d] + rt) / h)) + 1) for d in range(3)]
        if any(lo[d] > hi[d] for d in range(3)):
            continue
        sub = arr[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1]
        sub[_d2_block(pos, h, lo, hi) <= rt * rt] = value


def _unmark_by_sas(eps, xmin, h, sas, tree, srad, pdie, sdie):
    """第 3 步: 可及 SAS 点 srad 内的 pdie 面点设回 sdie。KD 树只用来找候选 (半径放宽 1e-6 Å),
    判定用与 markSphere 相同的网格坐标系算式。"""
    idx = np.argwhere(eps == pdie)
    if not len(idx) or not sas.shape[0]:
        return
    pts = np.stack([xmin[d] + h * idx[:, d] for d in range(3)], axis=1)
    cand = tree.query_ball_point(pts, srad + 1e-6)
    lens = np.fromiter((len(c) for c in cand), dtype=np.int64, count=len(cand))
    if lens.sum() == 0:
        return
    ci = np.repeat(np.arange(len(cand)), lens)
    sj = np.fromiter((j for c in cand for j in c), dtype=np.int64, count=int(lens.sum()))
    pos = sas[sj] - np.asarray(xmin)[None, :]
    fi = idx[ci].astype(np.float64)
    dx2 = (pos[:, 0] - h * fi[:, 0]) ** 2
    dy2 = (pos[:, 1] - h * fi[:, 1]) ** 2
    dz2 = (pos[:, 2] - h * fi[:, 2]) ** 2
    hit = np.zeros(len(idx), bool)
    np.logical_or.at(hit, ci, (dz2 + dy2) + dx2 <= srad * srad)
    eps[tuple(idx[hit].T)] = float(sdie)


def mol_faces_apbs(coords, radii, grid: GridSpec, pdie, sdie, srad, sdens, irad=0.0):
    c = np.asarray(coords, np.float64)
    r = np.asarray(radii, np.float64)
    lo = np.asarray(grid.origin)
    hi = lo + (np.asarray(grid.shape) - 1) * grid.h
    on_mesh = np.all((c > lo) & (c < hi), axis=1) & (r > VSMALL)
    sas = tree = None
    if srad > VSMALL:
        sas = sas_points(c, r, srad, ref_sphere(ref_sphere_npts(r, srad, irad, sdens)))
        tree = cKDTree(sas) if sas.shape[0] else None
    out = []
    for axis in range(3):
        xmin = _grid_min(grid, axis)
        eps = np.full(grid.shape, float(sdie))
        _mark_spheres(eps, xmin, grid.h, c[on_mesh], r[on_mesh] + srad, float(pdie))
        if tree is not None:
            _unmark_by_sas(eps, xmin, grid.h, sas, tree, srad, float(pdie), float(sdie))
        out.append(eps)
    return tuple(out)


def ion_access_apbs(coords, radii, grid: GridSpec, irad, ionic_strength):
    k = np.full(grid.shape, 1.0 if ionic_strength > 1e-12 else 0.0)  # VPMGSMALL
    if ionic_strength <= 1e-12:
        return k
    c = np.asarray(coords, np.float64)
    r = np.asarray(radii, np.float64)
    lo = np.asarray(grid.origin)
    hi = lo + (np.asarray(grid.shape) - 1) * grid.h
    keep = (r > VSMALL) & np.all((c >= lo - irad - r[:, None]) & (c <= hi + irad + r[:, None]), axis=1)
    _mark_spheres(k, _grid_min(grid, None), grid.h, c[keep], r[keep] + irad, 0.0)
    return k


def _shift(a: np.ndarray, di: int, dj: int, dk: int) -> np.ndarray:
    """b[i,j,k] = a[i+di, j+dj, k+dk], 越界为 0 (对应 C 循环里 if 条件不成立时不加)。"""
    out = np.zeros_like(a)
    n = a.shape
    src = tuple(slice(max(0, d), n[x] + min(0, d)) for x, d in enumerate((di, dj, dk)))
    dst = tuple(slice(max(0, -d), n[x] + min(0, -d)) for x, d in enumerate((di, dj, dk)))
    out[dst] = a[src]
    return out


#: 每个面方向的 9 个项 (数组号 1/2/3 = x/y/z 面, 偏移), 顺序与 vpmg.c 的加法顺序一致
_SMOL_TERMS = {
    0: [(0, 0, 0, 0), (1, 0, 0, 0), (2, 0, 0, 0), (1, 0, -1, 0), (2, 0, 0, -1),
        (1, 1, 0, 0), (2, 1, 0, 0), (1, 1, -1, 0), (2, 1, 0, -1)],
    1: [(1, 0, 0, 0), (0, 0, 0, 0), (2, 0, 0, 0), (0, -1, 0, 0), (2, 0, 0, -1),
        (0, 0, 1, 0), (2, 0, 1, 0), (0, -1, 1, 0), (2, 0, 1, -1)],
    2: [(2, 0, 0, 0), (0, 0, 0, 0), (1, 0, 0, 0), (0, -1, 0, 0), (1, 0, -1, 0),
        (0, 0, 0, 1), (1, 0, 0, 1), (0, -1, 0, 1), (1, 0, -1, 1)],
}


def smol_smooth(dielx, diely, dielz):
    """`srfm smol`: 快照 vpmg.c fillcoCoefMolDielSmooth (Bruccoleri 1997 九点调和平均)。

    输入输出都是 APBS 布局 [nx,ny,nz]。先取全部倒数再算 (与快照一致, 结果与遍历顺序无关);
    越界项按 C 代码的 if 条件不计入, 用补零的平移数组与计数数组实现, 加法顺序与 C 相同。
    """
    rec = [1.0 / np.asarray(a, np.float64) for a in (dielx, diely, dielz)]
    ones = np.ones_like(rec[0])
    out = []
    for axis in range(3):
        frac = np.zeros_like(rec[0])
        num = np.zeros_like(rec[0])
        for arr, di, dj, dk in _SMOL_TERMS[axis]:
            frac = frac + _shift(rec[arr], di, dj, dk)
            num = num + _shift(ones, di, dj, dk)
        out.append(num / frac)
    return tuple(out)
