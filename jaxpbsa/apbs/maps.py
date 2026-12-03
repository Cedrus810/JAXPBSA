"""APBS 输出 / usemap 图 -> JAXPBSA 离散布局 (附录 §1 READ diel/charge)。

APBS dielx 的节点 (i,j,k) 位于 (x_i + h/2, y_j, z_k), 数组仍是 nx×ny×nz (routines.c:2936-2942);
JAX eps_x[i] 是节点 i 与 i+1 之间的面, 形状 nx-1。取前 nx-1 层, i = nx-1 那层在盒外, 丢弃。
APBS charge 图单位 e/Å³ (vpmg.c Vpmg_fillArray VDT_CHARGE 与 fillcoChargeSpline1)。
"""
from __future__ import annotations

import numpy as np

from ..formats.dx import DXGrid
from ..pb.grid import GridSpec


def _close(a, b, h):
    return np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=1e-6 * h)


def grid_from_dx(dx: DXGrid) -> GridSpec:
    hx, hy, hz = dx.delta
    if not (np.isclose(hx, hy, rtol=1e-9) and np.isclose(hx, hz, rtol=1e-9)):
        raise ValueError(f"三轴间距 {dx.delta} 不相等, 第一批只支持等间距")
    return GridSpec(origin=tuple(float(v) for v in dx.origin), shape=tuple(dx.data.shape),
                    h=float(hx))


def _check(name, m: DXGrid, grid: GridSpec, shift):
    want = tuple(o + s for o, s in zip(grid.origin, shift))
    if tuple(m.data.shape) != grid.shape or not _close(m.origin, want, grid.h) \
            or not _close(m.delta, (grid.h,) * 3, grid.h):
        raise ValueError(f"{name}: shape {m.data.shape} origin {m.origin} delta {m.delta}, "
                         f"期望 shape {grid.shape} origin {want} delta {grid.h}")


def faces_from_apbs(dielx: DXGrid, diely: DXGrid, dielz: DXGrid, grid: GridSpec):
    h2 = grid.h / 2
    _check("dielx", dielx, grid, (h2, 0, 0))
    _check("diely", diely, grid, (0, h2, 0))
    _check("dielz", dielz, grid, (0, 0, h2))
    return dielx.data[:-1, :, :], diely.data[:, :-1, :], dielz.data[:, :, :-1]


def rho_from_apbs(charge: DXGrid, grid: GridSpec) -> np.ndarray:
    _check("charge", charge, grid, (0, 0, 0))
    return charge.data
