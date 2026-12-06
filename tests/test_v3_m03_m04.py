"""JAXPBSA 3.0 M03/M04（计划 docs/superpowers/plans/2026-12-04-jaxpbsa-3-0-m03-m04.md）。

容差依据：experiments/2026-12-04_jaxpbsa3_m03/probe_m03_tol.json（181 CPU fp64，33³ h=0.5，ion/dipole
× 线性/非线性 × zero/sdh）：∂J/∂v 与 −c·残差 ≤ 2.5e-16；线性零边界 J* 与 ½Σρu·h³ ≤ 3.1e-16；
非线性零边界 J* 与 APBS qf−diel−qm 口径 ≤ 1.6e-16；弱场斜率 2.0014/2.0003/2.0001。均取 × 10。
构图：2026-12-05 起 spl4 表面按 t 稳定求值（functional/surface.py；APBS 单项式写法的噪声使 jit 内外
差到 1.2e-7，见 experiments/2026-12-05_jaxpbsa3_m06/README.md）。spl2 与 2.0 逐位相同，spl4 与 2.0 只差
APBS 写法的求值噪声。
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpbsa.constants import BJERRUM_VAC
from jaxpbsa.engine import result as R
from jaxpbsa.functional import Ions, LinearSalt, PBModel, lower, metric_constant
from jaxpbsa.pb import PBParams
from jaxpbsa.pb.forces import make_force_solver
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.nonlinear_ions import npbe_energy_kT
from jaxpbsa.pb.observables import state_energy_volume_kT
from jaxpbsa.pb.single_state import SolveConfig

TOL_GRAD = 3e-15
TOL_J_VOLUME = 4e-15
TOL_J_APBS = 2e-15
TOL_SLOPE = 0.02

G = GridSpec((-8.0, -8.0, -8.0), (33, 33, 33), 0.5)
ION = (jnp.asarray([[0.13, 0.07, 0.21]]), jnp.asarray([1.0]), jnp.asarray([2.0]))
DIPOLE = (jnp.asarray([[-2.0, 0.13, 0.07], [2.0, -0.11, 0.05]]), jnp.asarray([1.0, -1.0]),
          jnp.asarray([1.8, 1.8]))
CFG = SolveConfig(tol=1e-12, max_iter=20000, newton_max_iter=60, newton_inner_tol=1e-3)
SALT = LinearSalt(0.15)
IONS = Ions((1.0, -1.0), (0.15, 0.15))


def _fields(model, sysm):
    c, q, r = sysm
    L = lower(model, G, float(r.max()))
    return L, jax.jit(L.fields)(c, q, r)


@pytest.mark.parametrize("electrolyte", [SALT, IONS], ids=["lpb", "npb"])
@pytest.mark.parametrize("boundary", ["zero", "sdh"])
def test_energy_gradient_is_residual(electrolyte, boundary):
    L, f = _fields(PBModel(eps_in=2.0, electrolyte=electrolyte, boundary=boundary), DIPOLE)
    v = jnp.asarray(np.random.default_rng(0).normal(size=G.shape)) * 3.0
    g = jax.grad(L.energy)(v, f)
    ref = -metric_constant(G.h) * L.residual(v, f)
    assert float(jnp.max(jnp.abs(g - ref)) / jnp.max(jnp.abs(ref))) <= TOL_GRAD
    assert float(jnp.max(jnp.abs(jnp.where(L.mask, 0.0, g)))) == 0.0


@pytest.mark.parametrize("srfm", ["spl2", "spl4"])
@pytest.mark.parametrize("boundary", ["zero", "sdh"])
def test_fields_match_2_0_force_path(boundary, srfm):
    """spl2：与 2.0 力路径逐位相同。spl4：3.0 按 t 稳定求值（functional/surface.py），与 2.0 的
    APBS 单项式写法只差后者的求值噪声：实测（probe_stable_noise.log）面因子 ≤ 1.1e-9、
    可及度 ≤ 1.2e-7，换成 ε 面 ≤ 76.5×1.1e-9、κ̄² ≤ 78.54·κ²×1.2e-7；容差取 × 10。"""
    c, q, r = ION
    L, f = _fields(PBModel(eps_in=2.0, electrolyte=SALT, boundary=boundary, srfm=srfm), ION)
    p = PBParams(eps_in=2.0, eps_out=78.54, ionic_strength_M=0.15, ion_radius=2.0,
                 gauss_selfcorr=False, tol=1e-6, max_iter=20000)
    o = make_force_solver(G, np.asarray(r), p, chgm="spl4", srfm=srfm, swin=0.3,
                          boundary=boundary, reference_boundary="zero", return_fields=True)(c, q, r)
    k2 = 78.54 * L.kappa2_phys
    tol = {"eps_x": 76.54 * 1.1e-8, "eps_y": 76.54 * 1.1e-8, "eps_z": 76.54 * 1.1e-8,
           "kbar2": k2 * 1.2e-6}
    for k in ("eps_x", "eps_y", "eps_z", "kbar2"):
        d = float(np.abs(np.asarray(o[k]) - np.asarray(getattr(f, k))).max())
        assert (d == 0.0) if srfm == "spl2" else (d <= tol[k]), (k, d)


def test_stable_spl4_surface_is_jit_invariant():
    """稳定求值后 jit 内外构图一致（实测 ≤ 9.4e-15，取 × 10）；APBS 单项式写法差到 1.2e-7。"""
    c, q, r = DIPOLE
    L = lower(PBModel(eps_in=2.0, electrolyte=SALT), G, 1.8)
    fe, fj = L.fields(c, q, r), jax.jit(L.fields)(c, q, r)
    for k in ("eps_x", "eps_y", "eps_z"):
        assert float(jnp.abs(getattr(fe, k) - getattr(fj, k)).max()) <= 76.54 * 1e-13
    assert float(jnp.abs(fe.kbar2 - fj.kbar2).max()) <= 78.54 * L.kappa2_phys * 1e-13


@pytest.mark.parametrize("sysm", [ION, DIPOLE], ids=["ion", "dipole"])
def test_stationary_value_linear_zero_boundary(sysm):
    L, f = _fields(PBModel(eps_in=2.0, electrolyte=SALT), sysm)
    res = L.solve(f, CFG)
    assert int(res.status) == R.CONVERGED and bool(res.grad_valid)
    j = L.energy(res.u, f)
    ref = state_energy_volume_kT(res.u, f.b * metric_constant(1.0), G)
    assert float(abs(j - ref) / abs(ref)) <= TOL_J_VOLUME


@pytest.mark.parametrize("sysm", [ION, DIPOLE], ids=["ion", "dipole"])
def test_stationary_value_nonlinear_matches_apbs_energy(sysm):
    m = PBModel(eps_in=2.0, electrolyte=IONS)
    L, f = _fields(m, sysm)
    res = L.solve(f, CFG)
    assert int(res.status) == R.CONVERGED
    j = L.energy(res.u, f)
    qf = metric_constant(G.h) * jnp.sum(f.b * res.u)
    ap = npbe_energy_kT(res.u, qf, f.eps_x, f.eps_y, f.eps_z, f.kbar2, G, 4 * np.pi * BJERRUM_VAC,
                        L.ion_q, L.ion_s, zkappa2=m.eps_out * m.kappa2_phys())
    assert float(abs(j - ap["total"]) / abs(ap["total"])) <= TOL_J_APBS


def test_weak_field_limit_is_quadratic():
    """J*_NPB/J*_LPB − 1 = O(t²)（总稿 §16.1 NPB weak-field limit）。"""
    c, q, r = DIPOLE
    lin = lower(PBModel(eps_in=2.0, electrolyte=SALT), G, 1.8)
    npb = lower(PBModel(eps_in=2.0, electrolyte=IONS), G, 1.8)
    fl_fn, fn_fn = jax.jit(lin.fields), jax.jit(npb.fields)
    rat = []
    for t in (0.4, 0.2, 0.1):
        fl, fn = fl_fn(c, q * t, r), fn_fn(c, q * t, r)
        rat.append(float(npb.energy(npb.solve(fn, CFG).u, fn) / lin.energy(lin.solve(fl, CFG).u, fl) - 1))
    slopes = [np.log(abs(rat[i] / rat[i + 1])) / np.log(2) for i in range(2)]
    assert all(abs(s - 2.0) <= TOL_SLOPE for s in slopes), slopes


def test_status_codes():
    L, f = _fields(PBModel(eps_in=2.0, electrolyte=SALT), DIPOLE)
    r = L.solve(f, SolveConfig(tol=1e-12, max_iter=3))
    assert int(r.status) == R.MAX_ITER and not bool(r.grad_valid)
    bad = f._replace(b=f.b.at[16, 16, 16].set(jnp.nan))
    r = L.solve(bad, CFG)
    assert int(r.status) == R.NONFINITE and not bool(r.grad_valid)
    with pytest.raises(RuntimeError):
        R.raise_if_failed(r)
    Ln, fn = _fields(PBModel(eps_in=2.0, electrolyte=IONS), DIPOLE)
    r = Ln.solve(fn, SolveConfig(tol=1e-14, max_iter=20000, newton_max_iter=1))
    assert int(r.status) == R.MAX_ITER and int(r.newton_steps) == 1


def test_capabilities_follow_smoothness():
    assert PBModel().capabilities()["hvp"]
    assert PBModel(electrolyte=IONS).capabilities()["hvp"]
    assert not PBModel(chgm="spl2").capabilities()["hvp"]
    assert PBModel(chgm="spl2").capabilities()["forces"]
    assert not PBModel(srfm="spl2").capabilities()["hvp"]
    with pytest.raises(ValueError):
        PBModel(srfm="gaussian")
