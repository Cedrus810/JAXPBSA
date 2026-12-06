"""Trilinear point-charge assignment (APBS chgm spl0) and the adjoint interpolation.

Assignment and interpolation share the same weights, so the discretised
reaction energy ½Σq·u(rᵢ) is self-consistent with the discretised source term.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from ..constants import BJERRUM_VAC
from .grid import GridSpec


def _weights(coords: jnp.ndarray, grid: GridSpec):
    """g = fractional node coordinate; i0 = floor(g); f = g - i0 ∈ [0,1)."""
    # dtype 跟着 coords 走。凡是"从零创建"的浮点数组都要显式带 dtype:
    # x64 开着时不带 dtype 默认就是 float64, 会把 fp32 路径静默提升回 fp64。
    origin = jnp.asarray(grid.origin, coords.dtype)
    g = (coords - origin) / grid.h
    i0 = jnp.floor(g).astype(jnp.int32)
    f = g - i0.astype(g.dtype)
    n = jnp.asarray(grid.shape)
    # box padding 保证原子在内部; jit 下无法布尔花式索引, 统一 clip + 权重置零
    ok = jnp.all((i0 >= 0) & (i0 + 1 < n), axis=1)
    i0 = jnp.clip(i0, 0, n - 2)
    return i0, f, ok


def assign_density(
    coords: jnp.ndarray,  # [N,3] Å
    q: jnp.ndarray,  # [N] e
    grid: GridSpec,
) -> jnp.ndarray:  # [nx,ny,nz], e/Å³
    i0, f, ok = _weights(coords, grid)
    rho = jnp.zeros(grid.shape, coords.dtype)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                idx = i0 + jnp.array([dx, dy, dz])
                w = ((1 - f[:, 0]) if dx == 0 else f[:, 0]) * (
                    (1 - f[:, 1]) if dy == 0 else f[:, 1]
                ) * ((1 - f[:, 2]) if dz == 0 else f[:, 2]) * ok
                rho = rho.at[tuple(idx.T)].add(q * w / grid.h**3)
    return rho


@jax.custom_jvp
def _bspline2_weight(x):
    m2m = jnp.where((x >= 0.0) & (x <= 2.0), 1.0 - jnp.abs(x - 1.0), 0.0)
    m2 = jnp.where((x >= 1.0) & (x <= 3.0), 1.0 - jnp.abs(x - 2.0), 0.0)
    return jnp.where((x >= 0.0) & (x <= 3.0),
                     0.5 * x * m2m + 0.5 * (3.0 - x) * m2, 0.0)


def _bspline2_derivative(x):
    return jnp.where((x > 0.0) & (x < 1.0), x,
                     jnp.where((x >= 1.0) & (x <= 2.0), 3.0 - 2.0 * x,
                               jnp.where((x > 2.0) & (x < 3.0), x - 3.0, 0.0)))


@_bspline2_weight.defjvp
def _bspline2_weight_jvp(primals, tangents):
    (x,), (x_dot,) = primals, tangents
    return _bspline2_weight(x), _bspline2_derivative(x) * x_dot


@jax.custom_jvp
def _bspline4_weight(x):
    one6, one8, one24 = 1.0 / 6.0, 1.0 / 8.0, 1.0 / 24.0
    out = jnp.zeros_like(x)
    m2 = x * x
    out = jnp.where((x > 0.0) & (x <= 1.0), one24 * m2 * m2, out)
    m = x - 1.0
    m2 = m * m
    out = jnp.where((x > 1.0) & (x <= 2.0),
                    -one8 + one6 * x + m2 * (0.25 + one6 * m - one6 * m2), out)
    m = x - 2.0
    m2 = m * m
    out = jnp.where((x > 2.0) & (x <= 3.0),
                    -13.0 / 24.0 + 0.5 * x + m2 * (-0.25 - 0.5 * m + 0.25 * m2), out)
    m = x - 3.0
    m2 = m * m
    out = jnp.where((x > 3.0) & (x <= 4.0),
                    47.0 / 24.0 - 0.5 * x + m2 * (-0.25 + 0.5 * m - one6 * m2), out)
    m = x - 4.0
    m2 = m * m
    out = jnp.where((x > 4.0) & (x <= 5.0),
                    17.0 / 24.0 - one6 * x + m2 * (0.25 - one6 * m + one24 * m2), out)
    return out


def _bspline4_derivative(x):
    one6, one3, two3, thirteen6 = 1.0 / 6.0, 1.0 / 3.0, 2.0 / 3.0, 13.0 / 6.0
    out = jnp.zeros_like(x)
    m2 = x * x
    out = jnp.where((x > 0.0) & (x <= 1.0), one6 * x * m2, out)
    m = x - 1.0
    m2 = m * m
    out = jnp.where((x > 1.0) & (x <= 2.0),
                    -one3 + 0.5 * x + m2 * (0.5 - two3 * m), out)
    m = x - 2.0
    m2 = m * m
    out = jnp.where((x > 2.0) & (x <= 3.0),
                    1.5 - 0.5 * x + m2 * (-1.5 + m), out)
    m = x - 3.0
    m2 = m * m
    out = jnp.where((x > 3.0) & (x <= 4.0),
                    1.0 - 0.5 * x + m2 * (1.5 - two3 * m), out)
    m = x - 4.0
    m2 = m * m
    out = jnp.where((x > 4.0) & (x <= 5.0),
                    -thirteen6 + 0.5 * x + m2 * (-0.5 + one6 * m), out)
    return out


@_bspline4_weight.defjvp
def _bspline4_weight_jvp(primals, tangents):
    (x,), (x_dot,) = primals, tangents
    return _bspline4_weight(x), _bspline4_derivative(x) * x_dot


def assign_density_bspline(coords: jnp.ndarray, q: jnp.ndarray, grid: GridSpec,
                           order: int) -> jnp.ndarray:
    """APBS chgm spl2/spl4 point-charge density in e/Å³.

    The existing trilinear ``assign_density`` (spl0) is unchanged.  As in APBS,
    atoms may sit up to one (spl2) or two (spl4) cells outside the box, but
    contributions whose target nodes lie outside the grid are dropped.
    """
    if order not in (2, 4):
        raise ValueError(f"order must be 2 or 4, got {order!r}")
    coords, q = jnp.asarray(coords), jnp.asarray(q)
    origin = jnp.asarray(grid.origin, coords.dtype)
    lo = origin - (1 if order == 2 else 2) * grid.h
    hi = origin + (jnp.asarray(grid.shape) - 1) * grid.h + (1 if order == 2 else 2) * grid.h
    ok = jnp.all((coords > lo) & (coords < hi), axis=1)
    fractional = (coords - origin) / grid.h
    base = jnp.floor(fractional).astype(jnp.int32)
    shift = 1.5 if order == 2 else 2.5
    weight = _bspline2_weight if order == 2 else _bspline4_weight
    rho = jnp.zeros(grid.shape, coords.dtype)
    scaled = jnp.where(ok, q / grid.h ** 3, 0.0)
    # APBS loops floor-reach through ceil+reach.  At non-grid positions the
    # extra ceil+reach endpoint has zero weight, but it must still be visited
    # to match the C loop bounds (and boundary charge accounting) exactly.
    offsets = range(-1, 3) if order == 2 else range(-2, 4)
    for dx in offsets:
        wx = weight(shift + base[:, 0] + dx - fractional[:, 0])
        for dy in offsets:
            wy = weight(shift + base[:, 1] + dy - fractional[:, 1])
            for dz in offsets:
                wz = weight(shift + base[:, 2] + dz - fractional[:, 2])
                idx = base + jnp.array([dx, dy, dz])
                valid = jnp.all((idx >= 0) & (idx < jnp.asarray(grid.shape)), axis=1)
                rho = rho.at[tuple(idx.T)].add(scaled * wx * wy * wz * valid)
    return rho


def _bspline_nodes(coords, grid: GridSpec, order: int):
    """Static-offset B-spline stencil as [N,K,3] indices and [N,K] weights."""
    if order not in (2, 4):
        raise ValueError(f"order must be 2 or 4, got {order!r}")
    coords = jnp.asarray(coords)
    origin = jnp.asarray(grid.origin, coords.dtype)
    reach = 1 if order == 2 else 2
    lo = origin - reach * grid.h
    hi = origin + (jnp.asarray(grid.shape) - 1) * grid.h + reach * grid.h
    ok = jnp.all((coords > lo) & (coords < hi), axis=1)
    fractional = (coords - origin) / grid.h
    base = jnp.floor(fractional).astype(jnp.int32)
    shift = 1.5 if order == 2 else 2.5
    weight = _bspline2_weight if order == 2 else _bspline4_weight
    offsets = jnp.asarray([(dx, dy, dz) for dx in range(-reach, reach + 2)
                           for dy in range(-reach, reach + 2)
                           for dz in range(-reach, reach + 2)], dtype=jnp.int32)
    idx = base[:, None, :] + offsets[None, :, :]
    x = shift + idx - fractional[:, None, :]
    w = weight(x[..., 0]) * weight(x[..., 1]) * weight(x[..., 2])
    valid = jnp.all((idx >= 0) & (idx < jnp.asarray(grid.shape)), axis=-1) & ok[:, None]
    return idx, w, valid


def assign_density_bspline_vectorized(coords: jnp.ndarray, q: jnp.ndarray, grid: GridSpec,
                                      order: int) -> jnp.ndarray:
    """Differentiable-friendly spline assignment with one scatter over all offsets.

    This is mathematically identical to :func:`assign_density_bspline`; the
    unrolled APBS reference implementation remains unchanged.  A single scatter
    avoids a 216-node reverse-mode graph for spl4 coordinate gradients.
    """
    coords, q = jnp.asarray(coords), jnp.asarray(q)
    idx, w, valid = _bspline_nodes(coords, grid, order)
    shape = jnp.asarray(grid.shape)
    idx = jnp.clip(idx, 0, shape - 1)
    values = q[:, None] * w * valid / grid.h ** 3
    rho = jnp.zeros(grid.shape, coords.dtype)
    return rho.at[tuple(idx.reshape(-1, 3).T)].add(values.reshape(-1))


def interpolate_bspline(phi: jnp.ndarray, coords: jnp.ndarray, grid: GridSpec,
                        order: int) -> jnp.ndarray:
    """B-spline interpolation of ``phi`` at atomic coordinates.

    This is the adjoint of :func:`assign_density_bspline_vectorized` with respect
    to the grid field, so ``sum(q * interpolate_bspline(phi))`` equals
    ``h**3 * sum(rho * phi)`` for the corresponding charge density.  It is used
    by the coordinate-force energy to keep the spl4 force C3 instead of falling
    back to trilinear point interpolation.
    """
    coords, phi = jnp.asarray(coords), jnp.asarray(phi)
    idx, w, valid = _bspline_nodes(coords, grid, order)
    idx = jnp.clip(idx, 0, jnp.asarray(grid.shape) - 1)
    values = phi[idx[..., 0], idx[..., 1], idx[..., 2]]
    return jnp.sum(w * values * valid, axis=1)


def source_term(rho: jnp.ndarray, grid: GridSpec) -> jnp.ndarray:
    """b = 4π·l_B,vac·ρ —— 在 (Å, e, kT/e) 无量纲化下的源项 (DESIGN.md §3.4)."""
    return 4.0 * jnp.pi * BJERRUM_VAC * rho


def interpolate(
    phi: jnp.ndarray,  # [nx,ny,nz], kT/e
    coords: jnp.ndarray,  # [N,3] Å
    grid: GridSpec,
) -> jnp.ndarray:  # [N], kT/e
    i0, f, ok = _weights(coords, grid)
    out = jnp.zeros(coords.shape[0], coords.dtype)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                idx = i0 + jnp.array([dx, dy, dz])
                w = ((1 - f[:, 0]) if dx == 0 else f[:, 0]) * (
                    (1 - f[:, 1]) if dy == 0 else f[:, 1]
                ) * ((1 - f[:, 2]) if dz == 0 else f[:, 2])
                out = out + w * phi[tuple(idx.T)] * ok
    return out


def inside_mask(coords: jnp.ndarray, grid: GridSpec) -> jnp.ndarray:
    """[N] bool: 原子的 8 个三线性节点是否全在网格内。False 的原子在 assign_density /
    interpolate 里权重为 0 —— 电荷被丢掉。独立入口用它报告, 不静默。"""
    _, _, ok = _weights(coords, grid)
    return ok
