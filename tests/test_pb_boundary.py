"""APBS bcfl sdh / mdh 边界 (2.0 Phase 3 Task 3.5)。现有 operator.dh_boundary_values 不动。"""
import math

import jax.numpy as jnp
import numpy as np
import pytest

from jaxpbsa.constants import BJERRUM_VAC
from jaxpbsa.pb.boundary import apbs_solute_center_radius, mdh_boundary_values, sdh_boundary_values
from jaxpbsa.pb.operator import coulomb_boundary_values

F64 = jnp.float64


def _multipolebc_ref(r, kappa, eps_p, eps_w, rad):
    """逐行照搬快照 vpmg.c multipolebc。"""
    eps_r = eps_w / eps_p
    t0 = (1.0 / eps_w) / r
    t1 = (1.0 / eps_w) * (-1.0) / r ** 3
    t2 = (1.0 / eps_w) * 3.0 / r ** 5
    if kappa < 1e-9:
        t1 = (3.0 * eps_r) / (1.0 + 2.0 * eps_r) * t1
        t2 = (5.0 * eps_r) / (2.0 + 3.0 * eps_r) * t2
    else:
        ka, kr = kappa * rad, kappa * r
        t0 = math.exp(ka - kr) / (1.0 + ka) * t0
        t1 = 3.0 * eps_r * math.exp(ka - kr) * (1.0 + kr) * t1
        t1 = t1 / (1.0 + ka + eps_r * (2.0 + 2.0 * ka + ka * ka))
        t2 = 5.0 * eps_r * math.exp(ka - kr) * (3.0 + 3.0 * kr + kr * kr) * t2
        t2 = t2 / (6.0 + 6.0 * ka + 2.0 * ka * ka + eps_r * (9.0 + 9.0 * ka + 4.0 * ka * ka + ka ** 3))
    return t0, t1, t2


def _sdh_ref(pt, coords, q, radii, eps_p, eps_w, kappa, lb):
    """逐行照搬快照 vpmg.c bcfl_sdh 的矩与取值。"""
    c = 0.5 * (coords.min(0) + coords.max(0))
    size = max(np.linalg.norm(x - c) + r for x, r in zip(coords, radii))
    ch, dip, quad = 0.0, np.zeros(3), np.zeros(9)
    for x, qi in zip(coords, q):
        xr, yr, zr = x - c
        ch += qi
        dip += np.array([xr, yr, zr]) * qi
        t = np.outer([xr, yr, zr], [xr, yr, zr]).ravel() * qi
        qave = (t[0] + t[4] + t[8]) / 3.0
        quad += 1.5 * (t - qave * np.array([1, 0, 0, 0, 1, 0, 0, 0, 1]))
    qq = quad / 3.0
    xr, yr, zr = pt - c
    t0, t1, t2 = _multipolebc_ref(math.sqrt(xr * xr + yr * yr + zr * zr), kappa, eps_p, eps_w, size)
    v = lb * ch * t0 - lb * (dip[0] * xr + dip[1] * yr + dip[2] * zr) * t1
    v += lb * (qq[0] * xr * xr + qq[4] * yr * yr + qq[8] * zr * zr) * t2
    v += lb * 2.0 * (qq[1] * xr * yr + qq[2] * xr * zr + qq[5] * yr * zr) * t2
    return v


@pytest.mark.parametrize("kappa", [0.0, 0.1281])
def test_sdh_matches_apbs_formula(kappa):
    rng = np.random.default_rng(5)
    coords = rng.normal(0, 2.0, (6, 3)); q = rng.normal(0, 0.5, 6); radii = rng.uniform(1.2, 2.0, 6)
    pts = rng.normal(0, 1, (7, 3)); pts = 20.0 * pts / np.linalg.norm(pts, axis=1, keepdims=True)
    got = np.asarray(sdh_boundary_values(jnp.asarray(pts, F64), jnp.asarray(coords, F64),
                                         jnp.asarray(q, F64), jnp.asarray(radii, F64),
                                         2.0, 78.54, kappa, lb=BJERRUM_VAC))
    want = [_sdh_ref(p, coords, q, radii, 2.0, 78.54, kappa, BJERRUM_VAC) for p in pts]
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-14)


def test_solute_center_and_radius_follow_apbs():
    coords = np.array([[0.0, 0, 0], [4.0, 2.0, -2.0]]); radii = np.array([1.5, 1.0])
    c, a = apbs_solute_center_radius(coords, radii)
    np.testing.assert_allclose(c, [2.0, 1.0, -1.0])
    np.testing.assert_allclose(a, math.sqrt(6.0) + 1.5)


def test_mdh_without_salt_equals_coulomb_in_solvent():
    rng = np.random.default_rng(6)
    coords = jnp.asarray(rng.normal(0, 2.0, (9, 3)), F64); q = jnp.asarray(rng.normal(0, 0.5, 9), F64)
    radii = jnp.asarray(rng.uniform(1.2, 2.0, 9), F64)
    pts = jnp.asarray(rng.normal(0, 10.0, (11, 3)) + 30.0, F64)
    got = mdh_boundary_values(pts, coords, q, radii, 78.54, 0.0, lb=BJERRUM_VAC)
    want = coulomb_boundary_values(pts, coords, q, 78.54)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-12)


def test_mdh_with_salt_matches_apbs_formula():
    coords = np.array([[0.0, 0, 0], [1.5, 0.3, -0.4]]); q = np.array([0.7, -0.2]); radii = np.array([1.8, 1.3])
    pt = np.array([[12.0, -3.0, 5.0]]); k = 0.1281
    d = np.linalg.norm(pt[0] - coords, axis=1)
    want = sum(BJERRUM_VAC / 78.54 * qi / di * math.exp(-k * (di - ri)) / (1 + k * ri)
               for qi, di, ri in zip(q, d, radii))
    got = mdh_boundary_values(jnp.asarray(pt, F64), jnp.asarray(coords, F64), jnp.asarray(q, F64),
                              jnp.asarray(radii, F64), 78.54, k, lb=BJERRUM_VAC)
    np.testing.assert_allclose(float(got[0]), want, rtol=1e-12)
