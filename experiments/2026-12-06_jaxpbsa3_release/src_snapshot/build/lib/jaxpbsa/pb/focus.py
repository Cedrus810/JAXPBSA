"""APBS focusing grids, shell interpolation and partitioned energy (Task 3.6).

Grid construction follows NOsh_setupCalcMGAUTO; interpolation follows
Vpmg_focusFillBound.  Existing single-grid boundaries are unchanged.
"""
from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np

from .. import ACCUM_DTYPE
from .grid import GridSpec

VSMALL = 1e-9
VREDFRAC = 0.25


def _triple(value):
    a = np.asarray(value, dtype=float)
    if a.ndim == 0:
        a = np.repeat(a, 3)
    if a.shape != (3,):
        raise ValueError(f"expected a scalar or three values, got {value!r}")
    return a


def focus_levels(cglen, fglen, ccenter, fcenter, dime) -> list[GridSpec]:
    """Build coarse-to-fine equal-spacing grids exactly as APBS mg-auto."""
    cl, fl = _triple(cglen), _triple(fglen)
    cc, fc = _triple(ccenter), _triple(fcenter)
    n = np.asarray(dime, dtype=int)
    if n.shape != (3,) or np.any(n < 2) or np.any(cl <= 0) or np.any(fl <= 0):
        raise ValueError("dime must be three integers >= 2 and grid lengths must be positive")
    ch, fh = cl / (n - 1), fl / (n - 1)
    if not (np.all(ch == ch[0]) and np.all(fh == fh[0])):
        raise ValueError("focusing currently requires equal spacing on all three axes")
    ratios = fh / ch
    nfocus = max((int(math.ceil(math.log(r) / math.log(VREDFRAC))) + 1
                  if r < VREDFRAC else 2) for r in ratios)
    # APBS stores physical grid lengths (not spacings) on each level.
    lengths = cl[None, :] * (fl / cl)[None, :] ** (np.arange(nfocus)[:, None] / (nfocus - 1))
    centers = np.empty((nfocus, 3))
    centers[0], centers[-1] = cc, fc
    for i in range(1, nfocus - 1):
        centers[i] = fc
    for i in range(1, nfocus):
        for axis in range(3):
            centers[i, axis] = _reposition(centers[i, axis], lengths[i, axis],
                                           centers[i - 1, axis], lengths[i - 1, axis],
                                           finest=(i == nfocus - 1), axis=axis)
    return [GridSpec(origin=tuple(float(centers[i, d] - 0.5 * lengths[i, d]) for d in range(3)),
                     shape=tuple(int(v) for v in n), h=float(lengths[i, 0] / (n[0] - 1)))
            for i in range(nfocus)]


def _reposition(center, length, prev_center, prev_length, *, finest: bool, axis: int = 0):
    """nosh.c NOsh_setupCalcMGAUTO 的单轴平移: 先查下端 (掉出则上移), 再用平移后的中心查上端
    (掉出则下移; 若此前已上移则两端都放不下, 报错)。最细层掉出直接报错。"""
    dofix = False
    lower = (prev_center - 0.5 * prev_length) - (center - 0.5 * length)
    if lower >= VSMALL:
        if finest:
            raise ValueError(f"Finest mesh has fallen off the coarser meshes (axis {axis}, lower end)")
        center += lower
        dofix = True
    upper = (center + 0.5 * length) - (prev_center + 0.5 * prev_length)
    if upper >= VSMALL:
        if finest:
            raise ValueError(f"Finest mesh has fallen off the coarser meshes (axis {axis}, upper end)")
        if dofix:
            raise ValueError(f"Both ends of the finer mesh do not fit in the bigger mesh (axis {axis})")
        center -= upper
    return center


def _point_potential_apbs(u, coords, grid: GridSpec):
    """Vpmg_qfEnergyPoint 的取值: ihi = ceil、ilo = floor, 两者都在 [0, n−1] 内才有效;
    恰在上界面时 ceil = floor = n−1, 取边界节点值 (charges.interpolate 在那里返回 0)。
    返回 (u(r), valid)。"""
    origin = jnp.asarray(grid.origin, coords.dtype)
    f = (coords - origin) / grid.h
    hi = jnp.ceil(f).astype(jnp.int32)
    lo = jnp.floor(f).astype(jnp.int32)
    n = jnp.asarray(grid.shape)
    valid = jnp.all((hi < n) & (lo >= 0), axis=1)
    hi = jnp.clip(hi, 0, n - 1)
    lo = jnp.clip(lo, 0, n - 1)
    d = f - lo.astype(f.dtype)
    dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
    g = lambda a, b, c: u[a, b, c]
    I, J, K = (hi[:, 0], lo[:, 0]), (hi[:, 1], lo[:, 1]), (hi[:, 2], lo[:, 2])
    val = (dx * dy * dz * g(I[0], J[0], K[0])
           + dx * (1.0 - dy) * dz * g(I[0], J[1], K[0])
           + dx * dy * (1.0 - dz) * g(I[0], J[0], K[1])
           + dx * (1.0 - dy) * (1.0 - dz) * g(I[0], J[1], K[1])
           + (1.0 - dx) * dy * dz * g(I[1], J[0], K[0])
           + (1.0 - dx) * (1.0 - dy) * dz * g(I[1], J[1], K[0])
           + (1.0 - dx) * dy * (1.0 - dz) * g(I[1], J[0], K[1])
           + (1.0 - dx) * (1.0 - dy) * (1.0 - dz) * g(I[1], J[1], K[1]))
    return jnp.where(valid, val, 0.0), valid


def interpolate_shell(u_coarse, coarse: GridSpec, fine: GridSpec) -> jnp.ndarray:
    """Trilinear coarse potential on the fine Dirichlet shell; interior is zero."""
    u = jnp.asarray(u_coarse)
    if tuple(u.shape) != coarse.shape:
        raise ValueError(f"coarse potential shape {u.shape} != {coarse.shape}")
    cl = np.asarray(coarse.origin) + (np.asarray(coarse.shape) - 1) * coarse.h
    fl = np.asarray(fine.origin) + (np.asarray(fine.shape) - 1) * fine.h
    if np.any(fl > cl + VSMALL) or np.any(np.asarray(fine.origin) < np.asarray(coarse.origin) - VSMALL):
        raise ValueError(f"fine mesh is not contained in coarse mesh: {fine} vs {coarse}")
    axes = [fine.origin[d] + jnp.arange(fine.shape[d], dtype=u.dtype) * fine.h for d in range(3)]
    grids = jnp.meshgrid(*axes, indexing="ij")
    fractional = [(grids[d] - coarse.origin[d]) / coarse.h for d in range(3)]
    lo = [jnp.floor(f).astype(jnp.int32) for f in fractional]
    hi = [jnp.ceil(f).astype(jnp.int32) for f in fractional]
    lo = [jnp.clip(v, 0, coarse.shape[d] - 1) for d, v in enumerate(lo)]
    hi = [jnp.clip(v, 0, coarse.shape[d] - 1) for d, v in enumerate(hi)]
    dx, dy, dz = [f - l for f, l in zip(fractional, lo)]
    value = (dx * dy * dz * u[hi[0], hi[1], hi[2]]
             + dx * (1 - dy) * dz * u[hi[0], lo[1], hi[2]]
             + dx * dy * (1 - dz) * u[hi[0], hi[1], lo[2]]
             + dx * (1 - dy) * (1 - dz) * u[hi[0], lo[1], lo[2]]
             + (1 - dx) * dy * dz * u[lo[0], hi[1], hi[2]]
             + (1 - dx) * (1 - dy) * dz * u[lo[0], lo[1], hi[2]]
             + (1 - dx) * dy * (1 - dz) * u[lo[0], hi[1], lo[2]]
             + (1 - dx) * (1 - dy) * (1 - dz) * u[lo[0], lo[1], lo[2]])
    interior = jnp.zeros(fine.shape, bool).at[1:-1, 1:-1, 1:-1].set(True)
    return jnp.where(interior, jnp.zeros_like(value), value)


def focus_energy_kT(u_levels, grids, coords, q) -> jnp.ndarray:
    """Linear PB energy with APBS atom partitioning across focusing levels.

    At each level, atoms inside (including its shell) use that level's potential;
    atoms outside retain the previous level's contribution.
    """
    coords, q = jnp.asarray(coords), jnp.asarray(q)
    energy = jnp.zeros((), ACCUM_DTYPE)
    previous = None
    previous_grid = None
    for u, grid in zip(u_levels, grids):
        lo = jnp.asarray(grid.origin, dtype=coords.dtype)
        hi = lo + (jnp.asarray(grid.shape) - 1) * grid.h
        inside = jnp.all((coords >= lo) & (coords <= hi), axis=1)
        contribution = q * _point_potential_apbs(u, coords, grid)[0]
        if previous is None:
            energy = jnp.sum(jnp.where(inside, contribution, 0.0), dtype=ACCUM_DTYPE)
        else:
            old = q * _point_potential_apbs(previous, coords, previous_grid)[0]
            energy = energy + jnp.sum(jnp.where(inside, contribution - old, 0.0), dtype=ACCUM_DTYPE)
        previous, previous_grid = u, grid
    return 0.5 * energy
