import numpy as np
import pytest

import jax.numpy as jnp

from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.observables import (
    atom_energy_kT,
    dielectric_energy_kT,
    sample_grid,
)


def vgrid_value_reference(u, pt, grid, snap=True):
    """Literal scalar transcription of APBS 3.4.1 Vgrid_value."""
    nx, ny, nz = u.shape
    hx = hy = hz = grid.h
    xmin, ymin, zmin = grid.origin
    xmax, ymax, zmax = (grid.origin[i] + (u.shape[i] - 1) * grid.h for i in range(3))
    ifloat, jfloat, kfloat = ((np.asarray(pt[i]) - grid.origin[i]) / grid.h for i in range(3))
    ihi, jhi, khi = (int(v) for v in np.ceil([ifloat, jfloat, kfloat]))
    ilo, jlo, klo = (int(v) for v in np.floor([ifloat, jfloat, kfloat]))
    if snap:
        compare = 1e-4
        if abs(pt[0] - xmin) < compare:
            ilo = 0
        if abs(pt[1] - ymin) < compare:
            jlo = 0
        if abs(pt[2] - zmin) < compare:
            klo = 0
        if abs(pt[0] - xmax) < compare:
            ihi = nx - 1
        if abs(pt[1] - ymax) < compare:
            jhi = ny - 1
        if abs(pt[2] - zmax) < compare:
            khi = nz - 1
    # C stores the indices as size_t: negative values wrap and fail these tests.
    if not (0 <= ihi < nx and 0 <= jhi < ny and 0 <= khi < nz
            and 0 <= ilo < nx and 0 <= jlo < ny and 0 <= klo < nz):
        return 0.0
    dx, dy, dz = ifloat - ilo, jfloat - jlo, kfloat - klo
    return (dx * dy * dz * u[ihi, jhi, khi]
            + dx * (1.0 - dy) * dz * u[ihi, jlo, khi]
            + dx * dy * (1.0 - dz) * u[ihi, jhi, klo]
            + dx * (1.0 - dy) * (1.0 - dz) * u[ihi, jlo, klo]
            + (1.0 - dx) * dy * dz * u[ilo, jhi, khi]
            + (1.0 - dx) * (1.0 - dy) * dz * u[ilo, jlo, khi]
            + (1.0 - dx) * dy * (1.0 - dz) * u[ilo, jhi, klo]
            + (1.0 - dx) * (1.0 - dy) * (1.0 - dz) * u[ilo, jlo, klo])


def test_sample_grid_matches_literal_apbs_reference_bitwise():
    grid = GridSpec(origin=(-1.0, 2.0, -0.5), shape=(3, 4, 5), h=0.5)
    u = np.arange(60, dtype=np.float64).reshape(3, 4, 5) / 7.0
    points = np.array([
        [-1.0, 2.0, -0.5], [0.0, 3.5, 1.5],
        [-0.73, 2.91, 0.61], [-1.0 + 5e-5, 2.0 - 5e-5, -0.5],
        [0.0 - 5e-5, 3.5, 1.5 + 5e-5], [-1.01, 2.0, -0.5],
    ])
    got = np.asarray(sample_grid(jnp.asarray(u), jnp.asarray(points), grid))
    want = np.array([vgrid_value_reference(u, p, grid) for p in points])
    np.testing.assert_array_equal(got, want)


def test_qf_atom_sampler_does_not_snap_near_boundary():
    grid = GridSpec(origin=(0.0, 0.0, 0.0), shape=(3, 3, 3), h=1.0)
    u = np.ones((3, 3, 3), dtype=np.float64)
    points = np.array([[2.0 + 5e-5, 1.0, 1.0], [2.0, 1.0, 1.0]])
    # Vgrid_value snaps the first point to x=2; Vpmg_qfAtomEnergy does not.
    assert float(sample_grid(jnp.asarray(u), jnp.asarray(points[:1]), grid)[0]) == 1.0
    assert float(sample_grid(jnp.asarray(u), jnp.asarray(points[:1]), grid, snap=False)[0]) == 0.0


def test_atom_energy_is_half_charge_times_unsnapped_grid_value():
    grid = GridSpec(origin=(0.0, 0.0, 0.0), shape=(3, 3, 3), h=1.0)
    u = jnp.arange(27, dtype=jnp.float64).reshape(3, 3, 3)
    c = jnp.array([[0.2, 0.3, 0.4], [1.0, 1.0, 1.0]], dtype=jnp.float64)
    q = jnp.array([2.0, -1.0], dtype=jnp.float64)
    want = 0.5 * np.asarray(q) * np.array([
        vgrid_value_reference(np.asarray(u), p, grid, snap=False) for p in np.asarray(c)
    ])
    np.testing.assert_array_equal(np.asarray(atom_energy_kT(u, c, q, grid)), want)


def test_dielectric_energy_face_sum():
    grid = GridSpec(origin=(0.0, 0.0, 0.0), shape=(3, 4, 5), h=0.5)
    u = np.arange(60, dtype=np.float64).reshape(3, 4, 5) / 11.0
    ex = np.arange(np.prod((2, 4, 5)), dtype=np.float64).reshape(2, 4, 5) / 13.0 + 1.0
    ey = np.arange(np.prod((3, 3, 5)), dtype=np.float64).reshape(3, 3, 5) / 17.0 + 1.0
    ez = np.arange(np.prod((3, 4, 4)), dtype=np.float64).reshape(3, 4, 4) / 19.0 + 1.0
    zmagic = 123.4
    want = (0.5 * grid.h ** 3 / zmagic * (
        np.sum(ex * (np.diff(u, axis=0) / grid.h) ** 2)
        + np.sum(ey * (np.diff(u, axis=1) / grid.h) ** 2)
        + np.sum(ez * (np.diff(u, axis=2) / grid.h) ** 2)))
    got = dielectric_energy_kT(jnp.asarray(u), jnp.asarray(ex), jnp.asarray(ey), jnp.asarray(ez),
                               grid, zmagic=zmagic)
    np.testing.assert_allclose(float(got), want, rtol=1e-15, atol=1e-15)


# ---- 2026-12-03 验收修复: LPBE 有盐时的 mobile charge energy ----
def test_mobile_energy_matches_apbs_linear_formula():
    """快照 vpmg.c Vpmg_qmEnergyNONLIN 的线性分支: ½·Σ pvec·zkappa2·κ·u²·h³/zmagic
    (mg-manual 时 pvec ≡ 1)。这里 κ̄² = zkappa2·κ 已合并。"""
    from jaxpbsa.pb.observables import mobile_energy_kT
    rng = np.random.default_rng(11)
    u = rng.normal(0, 2.0, (5, 4, 6)); k2 = rng.uniform(0, 1.3, (5, 4, 6)) * (rng.random((5, 4, 6)) > 0.4)
    from jaxpbsa.pb.grid import GridSpec
    g = GridSpec(origin=(0.0, 0.0, 0.0), shape=(5, 4, 6), h=0.5)
    want = 0.5 * float(np.sum(k2 * u * u)) * 0.5 ** 3 / 7042.98
    np.testing.assert_allclose(float(mobile_energy_kT(u, k2, g, zmagic=7042.98)), want, rtol=1e-13)
