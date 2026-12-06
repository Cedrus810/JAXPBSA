"""电势场 -> 原子势与能量 (2.0 设计稿 §数学和求解策略 第三段)。

分配与插值共用 charges._weights, 离散自能在两态差里抵消。
"""
from __future__ import annotations

import jax.numpy as jnp

from .. import ACCUM_DTYPE
from ..constants import KT_TO_KCAL
from .charges import interpolate, interpolate_bspline
from .grid import GridSpec


def atom_potentials(u: jnp.ndarray, coords: jnp.ndarray, grid: GridSpec) -> jnp.ndarray:
    """[N] kT/e, 三线性插值; 网格外原子为 0 (同 charges.interpolate)。"""
    return interpolate(u, coords, grid)


def sample_grid(u: jnp.ndarray, coords: jnp.ndarray, grid: GridSpec, *,
                snap: bool = True) -> jnp.ndarray:
    """Trilinear samples of ``u`` at ``coords``, matching APBS ``Vgrid_value``.

    The eight terms and their parenthesization follow ``src/mg/vgrid.c``.
    ``Vgrid_value`` snaps indices (not coordinates) within 1e-4 Angstrom of
    either boundary.  ``Vpmg_qfAtomEnergy`` uses the same interpolation but
    without this snap, hence ``snap=False`` for per-atom fixed-charge energy.
    Points whose two bracketing indices are not both on the grid return zero.
    """
    u = jnp.asarray(u)
    coords = jnp.asarray(coords)
    origin = jnp.asarray(grid.origin, dtype=coords.dtype)
    shape = jnp.asarray(grid.shape)
    f = (coords - origin) / grid.h
    hi = jnp.ceil(f).astype(jnp.int32)
    lo = jnp.floor(f).astype(jnp.int32)
    if snap:
        lo = jnp.where(jnp.abs(coords - origin) < 1e-4, 0, lo)
        upper = jnp.asarray(grid.origin) + (jnp.asarray(grid.shape) - 1) * grid.h
        hi = jnp.where(jnp.abs(coords - upper) < 1e-4, shape - 1, hi)
    valid = jnp.all((lo >= 0) & (hi >= 0) & (lo < shape) & (hi < shape), axis=-1)
    lo_safe = jnp.clip(lo, 0, shape - 1)
    hi_safe = jnp.clip(hi, 0, shape - 1)
    dx = f[:, 0] - lo[:, 0]
    dy = f[:, 1] - lo[:, 1]
    dz = f[:, 2] - lo[:, 2]

    def at(i, j, k):
        return u[hi_safe[:, 0] if i else lo_safe[:, 0],
                 hi_safe[:, 1] if j else lo_safe[:, 1],
                 hi_safe[:, 2] if k else lo_safe[:, 2]]

    value = (dx * dy * dz * at(1, 1, 1)
             + dx * (1.0 - dy) * dz * at(1, 0, 1)
             + dx * dy * (1.0 - dz) * at(1, 1, 0)
             + dx * (1.0 - dy) * (1.0 - dz) * at(1, 0, 0)
             + (1.0 - dx) * dy * dz * at(0, 1, 1)
             + (1.0 - dx) * (1.0 - dy) * dz * at(0, 0, 1)
             + (1.0 - dx) * dy * (1.0 - dz) * at(0, 1, 0)
             + (1.0 - dx) * (1.0 - dy) * (1.0 - dz) * at(0, 0, 0))
    return jnp.where(valid, value, jnp.zeros_like(value))


def atom_energy_kT(u, coords, q, grid: GridSpec) -> jnp.ndarray:
    """APBS per-atom fixed-charge energy: 1/2 q_i u(r_i), in kT.

    Uses ``Vpmg_qfAtomEnergy`` interpolation (no ``Vgrid_value`` boundary snap).
    """
    return 0.5 * jnp.asarray(q) * sample_grid(u, coords, grid, snap=False)


def dielectric_energy_kT(u, eps_x, eps_y, eps_z, grid: GridSpec, *,
                         zmagic: float) -> jnp.ndarray:
    """Manual-grid LPBE field energy, matching ``Vpmg_dielEnergy``.

    APBS uses ``pvec=1`` for manual grids.  The face sum excludes the final
    node on each axis and has prefactor 0.5*h^3/zmagnetic.
    """
    u = jnp.asarray(u)
    energy = (jnp.sum(jnp.asarray(eps_x) * ((u[1:, :, :] - u[:-1, :, :]) / grid.h) ** 2,
                      dtype=ACCUM_DTYPE)
              + jnp.sum(jnp.asarray(eps_y) * ((u[:, 1:, :] - u[:, :-1, :]) / grid.h) ** 2,
                        dtype=ACCUM_DTYPE)
              + jnp.sum(jnp.asarray(eps_z) * ((u[:, :, 1:] - u[:, :, :-1]) / grid.h) ** 2,
                        dtype=ACCUM_DTYPE))
    return 0.5 * grid.h ** 3 * energy / zmagic


def mobile_energy_kT(u, kbar2, grid: GridSpec, *, zmagic: float) -> jnp.ndarray:
    """LPBE mobile-charge energy, matching the linear branch of ``Vpmg_qmEnergyNONLIN``:
    ½·Σ pvec·zkappa2·κ·u²·h³/zmagic (pvec ≡ 1 for manual grids; κ̄² = zkappa2·κ here)."""
    u = jnp.asarray(u)
    return 0.5 * jnp.sum(jnp.asarray(kbar2) * u * u, dtype=ACCUM_DTYPE) * grid.h ** 3 / zmagic


def state_energy_kT(u, coords, q, grid: GridSpec) -> jnp.ndarray:
    """单态 ½Σqᵢu(rᵢ), 单位 kT。APBS lpbe + chgm spl0 的 `calcenergy total` 同一定义
    (快照 src/mg/vpmg.c Vpmg_energy: 无盐或线性时 totEnergy = 0.5*qfEnergy; qfEnergyPoint 用三线性取值)。"""
    return 0.5 * jnp.sum(q * interpolate(u, coords, grid), dtype=ACCUM_DTYPE)


def state_energy_volume_kT(u, rho, grid: GridSpec) -> jnp.ndarray:
    """APBS spl2/usemap-charge linear energy: ½Σρu·h³, in kT."""
    return 0.5 * jnp.sum(rho * u, dtype=ACCUM_DTYPE) * grid.h ** 3


def state_energy_bspline_kT(u, coords, q, grid: GridSpec, order: int) -> jnp.ndarray:
    """Spline point energy ½Σqᵢ·B_order u(rᵢ), consistent with spline assignment."""
    return 0.5 * jnp.sum(q * interpolate_bspline(u, coords, grid, order), dtype=ACCUM_DTYPE)


def reaction_energy_kcal(u_solv, u_ref, coords, q, grid: GridSpec) -> jnp.ndarray:
    """½Σqᵢ(u_solv,i − u_ref,i)·kT, kcal/mol。与原 energy._finish 第一行逐运算相同。"""
    u_reac = interpolate(u_solv, coords, grid) - interpolate(u_ref, coords, grid)
    return 0.5 * jnp.sum(q * u_reac, dtype=ACCUM_DTYPE) * KT_TO_KCAL
