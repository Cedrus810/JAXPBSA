import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxpbsa
from jaxpbsa.openmm_io import load_canonical
from jaxpbsa.pb import PBParams, make_force_solver, make_grid
from jaxpbsa.pb.grid import GridSpec

F64 = jnp.float64


@pytest.fixture(autouse=True)
def fp64():
    old = jaxpbsa.dtype()
    jaxpbsa.set_precision(64)
    yield
    jaxpbsa.set_precision(32 if old == jnp.float32 else 64)


def _grid(n=17, h=0.5):
    return GridSpec(origin=(-0.5 * (n - 1) * h,) * 3, shape=(n, n, n), h=h)


def _params(**overrides):
    kw = dict(surface="gaussian", gauss_selfcorr=False, ionic_strength_M=0.0,
              swin=0.0, tol=1e-10, max_iter=5000, precond="jacobi", ref_solver="pcg")
    kw.update(overrides)
    return PBParams(**kw)


def _cases():
    return {
        "ion": (np.array([[0.13, 0.07, 0.21]]), np.array([1.0]), np.array([2.0])),
        "dipole": (np.array([[-0.7, 0.11, 0.09], [0.8, -0.13, 0.05]]),
                   np.array([1.0, -1.0]), np.array([1.8, 1.8])),
    }


def _central_force(fn, coords, q, radii, index, step=1e-5):
    cp, cm = coords.copy(), coords.copy()
    cp[index] += step
    cm[index] -= step
    ep = float(fn(jnp.asarray(cp), q, radii)["energy_kcal_mol"])
    em = float(fn(jnp.asarray(cm), q, radii)["energy_kcal_mol"])
    return -(ep - em) / (2 * step)


@pytest.mark.parametrize("chgm", ["spl2", "spl4"])
@pytest.mark.parametrize("name", ["ion", "dipole"])
def test_force_matches_central_difference(chgm, name):
    coords, q_np, r_np = _cases()[name]
    grid = _grid()
    fn = make_force_solver(grid, r_np, _params(), chgm=chgm,
                           boundary="zero", reference_boundary="zero")
    q, radii = jnp.asarray(q_np), jnp.asarray(r_np)
    out = fn(jnp.asarray(coords), q, radii)
    assert bool(out["converged"])
    force = np.asarray(out["force_kcal_mol_A"])
    for index in np.ndindex(coords.shape):
        fd = _central_force(fn, coords, q, radii, index)
        np.testing.assert_allclose(force[index], fd, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("boundary", ["dh_netcharge", "mdh", "sdh"])
def test_coordinate_dependent_boundary_force_matches_central_difference(boundary):
    coords, q_np, r_np = _cases()["dipole"]
    grid = _grid()
    fn = make_force_solver(grid, r_np, _params(), chgm="spl2",
                           boundary=boundary, reference_boundary="coulomb")
    q, radii = jnp.asarray(q_np), jnp.asarray(r_np)
    out = fn(jnp.asarray(coords), q, radii)
    assert bool(out["converged"])
    for index in [(0, 0), (1, 2)]:
        fd = _central_force(fn, coords, q, radii, index)
        np.testing.assert_allclose(out["force_kcal_mol_A"][index], fd, rtol=2e-5, atol=2e-6)


def test_s4_ligand_force_matches_central_difference():
    d = load_canonical()
    idx = np.asarray(d["ligand_idx"])
    coords = np.asarray(d["positions_A"])[idx]
    q = np.asarray(d["charge"])[idx]
    radii = np.asarray(d["radii"])[idx]
    grid = make_grid(coords[None], 1.0, padding=6.0)
    fn = make_force_solver(grid, radii, _params(tol=1e-9), chgm="spl2",
                           boundary="dh_netcharge", reference_boundary="coulomb")
    qj, rj = jnp.asarray(q), jnp.asarray(radii)
    out = fn(jnp.asarray(coords), qj, rj)
    assert bool(out["converged"])
    # 原子 90 附近有格点落在 Gaussian 3σ 紧凑截断边界；微小扰动会跨截断，
    # 有限差分与该处单侧导数不可比。选远离截断的原子做平滑区验证。
    for index in [(0, 0), (45, 1), (100, 2), (179, 1)]:
        fd = _central_force(fn, coords, qj, rj, index)
        np.testing.assert_allclose(out["force_kcal_mol_A"][index], fd, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("surface", ["binary", "fraction", "gaussian_gap"])
def test_piecewise_constant_surfaces_are_rejected(surface):
    coords, _, radii = _cases()["ion"]
    with pytest.raises(ValueError, match="gaussian"):
        make_force_solver(_grid(), radii, _params(surface=surface))


def test_nonlinear_and_invalid_chgm_are_rejected():
    coords, _, radii = _cases()["ion"]
    with pytest.raises(ValueError, match="线性"):
        make_force_solver(_grid(), radii, _params(nonlinear=True))
    with pytest.raises(ValueError, match="chgm"):
        make_force_solver(_grid(), radii, _params(), chgm="spl0")


def test_gauss_selfcorr_is_rejected():
    # 自项修正表按 spl0 标定且对坐标不光滑 (2026-12-03 验收：默认 True 时单离子能量
    # −328.50 → −1133.12 kcal/mol，跨格子中点力 +103.2 → −104.9)
    _, _, radii = _cases()["ion"]
    with pytest.raises(ValueError, match="gauss_selfcorr"):
        make_force_solver(_grid(), radii, _params(gauss_selfcorr=True))



# ---- Phase 4.4: APBS spline 表面 (srfm spl2/spl4) 的坐标力 ----
@pytest.mark.parametrize("srfm", ["spl2", "spl4"])
@pytest.mark.parametrize("chgm", ["spl2", "spl4"])
@pytest.mark.parametrize("name", ["ion", "dipole"])
def test_spline_surface_force_matches_central_difference(srfm, chgm, name):
    coords, q_np, r_np = _cases()[name]
    fn = make_force_solver(_grid(), r_np, _params(), chgm=chgm, boundary="zero",
                           reference_boundary="zero", srfm=srfm, swin=0.3)
    q, radii = jnp.asarray(q_np), jnp.asarray(r_np)
    out = fn(jnp.asarray(coords), q, radii)
    assert bool(out["converged"])
    force = np.asarray(out["force_kcal_mol_A"])
    # spl4 表面的七次多项式有 ~4e-10 的求值噪声, 差分步长取 δ 扫描的平衡点 1e-4
    # (tests/test_pb_surface_spline.py 注释); spl2 沿用 1e-5
    step = 1e-5 if srfm == "spl2" else 1e-4
    for index in np.ndindex(coords.shape):
        fd = _central_force(fn, coords, q, radii, index, step=step)
        np.testing.assert_allclose(force[index], fd, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("srfm", ["spl2", "spl4"])
def test_spline_surface_force_with_salt(srfm):
    # 有盐: κ̄² 随坐标变化, 离子可及度用 R + ion_radius
    coords, q_np, r_np = _cases()["dipole"]
    fn = make_force_solver(_grid(), r_np, _params(ionic_strength_M=0.15), chgm="spl2",
                           boundary="mdh", reference_boundary="coulomb", srfm=srfm, swin=0.3)
    q, radii = jnp.asarray(q_np), jnp.asarray(r_np)
    out = fn(jnp.asarray(coords), q, radii)
    assert bool(out["converged"])
    for index in [(0, 0), (1, 2)]:
        fd = _central_force(fn, coords, q, radii, index, step=1e-5 if srfm == "spl2" else 1e-4)
        np.testing.assert_allclose(out["force_kcal_mol_A"][index], fd, rtol=2e-5, atol=2e-6)


def test_spline_surface_ignores_params_surface_and_rejects_bad_srfm():
    _, _, radii = _cases()["ion"]
    make_force_solver(_grid(), radii, _params(surface="binary", gauss_selfcorr=True), srfm="spl2")
    with pytest.raises(ValueError, match="srfm"):
        make_force_solver(_grid(), radii, _params(), srfm="spl3")
    with pytest.raises(ValueError, match="swin"):
        make_force_solver(_grid(), radii, _params(), srfm="spl2", swin=0.0)
