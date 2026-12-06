"""力的 qf/db/ib 分量 (计划 docs/superpowers/plans/2026-12-03-jaxpbsa-2-0-calcforce.md Task C1)。

1. JAX 分量之和 = 总力。
2. 在同一个 JAX 收敛解上, APBS 公式参照 (apbs/forces_ref.py) 与 JAX 分量逐原子一致。
3. 参照的跳过 / 中止条件。
"""
import jax.numpy as jnp
import numpy as np
import pytest

import jaxpbsa
from jaxpbsa.apbs import forces_ref
from jaxpbsa.apbs.constants import apbs_zkappa2, apbs_zmagic
from jaxpbsa.constants import KT_TO_KCAL
from jaxpbsa.pb import PBParams, make_force_solver
from jaxpbsa.pb.grid import GridSpec


@pytest.fixture(autouse=True)
def fp64():
    old = jaxpbsa.dtype()
    jaxpbsa.set_precision(64)
    yield
    jaxpbsa.set_precision(32 if old == jnp.float32 else 64)


DIPOLE = (np.array([[-0.7, 0.11, 0.09], [0.8, -0.13, 0.05]]), np.array([1.0, -1.0]),
          np.array([1.8, 1.8]))


def _grid(n=33, h=0.5):
    return GridSpec(origin=(-0.5 * (n - 1) * h,) * 3, shape=(n, n, n), h=h)


def _params(**kw):
    base = dict(surface="gaussian", gauss_selfcorr=False, ionic_strength_M=0.15, swin=0.0,
                tol=1e-12, max_iter=20000, precond="jacobi", ref_solver="pcg")
    base.update(kw)
    return PBParams(**base)


def test_components_sum_to_total_force():
    c, q, r = DIPOLE
    g = _grid(17)
    kw = dict(chgm="spl2", boundary="mdh", reference_boundary="zero", srfm="spl2", swin=0.3)
    tot = make_force_solver(g, r, _params(), **kw)(jnp.asarray(c), jnp.asarray(q), jnp.asarray(r))
    comp = make_force_solver(g, r, _params(), components=True, **kw)(
        jnp.asarray(c), jnp.asarray(q), jnp.asarray(r))
    s = np.asarray(comp["qf"] + comp["db"] + comp["ib"] + comp["bc"])
    np.testing.assert_allclose(s, np.asarray(comp["force_kcal_mol_A"]), rtol=0, atol=1e-12)
    # 拆分量各自走独立的伴随求解, 与不拆时只差 PCG 容差 (tol 1e-12) 级别
    np.testing.assert_allclose(s, np.asarray(tot["force_kcal_mol_A"]), rtol=1e-8, atol=1e-9)
    assert float(np.abs(comp["ib"]).max()) > 0 and float(np.abs(comp["bc"]).max()) > 0


@pytest.mark.parametrize("srfm", ["spl2", "spl4"])
@pytest.mark.parametrize("chgm", ["spl2", "spl4"])
def test_components_match_apbs_formulas_on_same_potential(srfm, chgm):
    c, q, r = DIPOLE
    g = _grid()
    p = _params()
    fn = make_force_solver(g, r, p, chgm=chgm, boundary="zero", reference_boundary="zero",
                           srfm=srfm, swin=0.3, components=True, constants="apbs",
                           return_fields=True)
    out = fn(jnp.asarray(c), jnp.asarray(q), jnp.asarray(r))
    assert bool(out["converged"])
    zk2, zm = apbs_zkappa2(0.15, p.eps_out), apbs_zmagic()
    o_s, o_c = int(srfm[-1]), int(chgm[-1])
    us, ur = np.asarray(out["u_solvent"]), np.asarray(out["u_ref"])
    ref = {
        "qf": forces_ref.qf_force(us, c, q, g, o_c) - forces_ref.qf_force(ur, c, q, g, o_c),
        "db": forces_ref.db_force(us, out["eps_x"], out["eps_y"], out["eps_z"], c, r, g, o_s,
                                  0.3, 1.4, p.eps_in, p.eps_out, zm),
        "ib": forces_ref.ib_force(us, np.asarray(out["kbar2"]) / zk2, c, r, g, o_s, 0.3,
                                  p.ion_radius, zk2, zm),
    }
    report = {}
    for k, v in ref.items():
        mine = np.asarray(out[k]) / KT_TO_KCAL          # kcal/mol/Å → kT/Å
        report[k] = float(np.max(np.abs(mine - v)) / np.max(np.abs(v)))
        assert np.max(np.abs(v)) > 0, k
    print(srfm, chgm, report)
    # 判据 = 实测峰值 ×10 (同 4.1 的定法, 2026-12-04 实测):
    #   srfm spl2: qf/db/ib ≤ 2.3e-12 / 1.0e-13 / 1.1e-11 → 1e-10;
    #   srfm spl4: db 8.1e-8、ib 4.4e-6 → 5e-5。来源是七次多项式按单项式求值的抵消:
    #   R+irad = 3.8 Å 时 ε·Σ|c_k|e^k = 3.0e-7, fp64 值与导数对 40 位精确值的最大差 1.5e-7
    #   (R = 1.8 Å 时 2.3e-9), APBS 公式与 JAX 各带这一噪声, 归一化梯度再除以 χ 放大。
    tol = 1e-10 if srfm == "spl2" else 5e-5
    for k, rel in report.items():
        assert rel < tol, (k, report)
    np.testing.assert_allclose(np.asarray(out["bc"]), 0.0, atol=0)


def test_db_skips_atoms_near_box_and_raises_when_range_hits_edge():
    g = _grid(17)
    u = np.zeros(g.shape)
    e = [np.ones((16, 17, 17)), np.ones((17, 16, 17)), np.ones((17, 17, 16))]
    # 离盒面 3.0 Å < R+w+srad = 1.8+0.3+1.4: 跳过 (APBS 警告, 力为 0)
    f = forces_ref.db_force(u, *e, np.array([[1.0, 0.0, 0.0]]), np.array([1.8]), g, 2, 0.3, 1.4,
                            1.0, 78.54, apbs_zmagic())
    assert np.all(f == 0.0)
    # 离盒面 3.6 Å > 3.5, 但 floor((pos − rtot)/h) = 0 < 1: APBS VASSERT 中止
    with pytest.raises(ValueError, match="VASSERT"):
        forces_ref.db_force(u, *e, np.array([[-0.4, 0.0, 0.0]]), np.array([1.8]), g, 2, 0.3, 1.4,
                            1.0, 78.54, apbs_zmagic())


def test_ib_zero_without_salt_and_db_zero_for_uniform_dielectric():
    g = _grid(17)
    u = np.random.default_rng(0).normal(size=g.shape)
    c, q, r = DIPOLE
    acc = np.ones(g.shape)
    assert np.all(forces_ref.ib_force(u, acc, c, r, g, 2, 0.3, 2.0, 0.0, apbs_zmagic()) == 0.0)
    e = [np.ones((16, 17, 17)), np.ones((17, 16, 17)), np.ones((17, 17, 16))]
    assert np.all(forces_ref.db_force(u, *e, c, r, g, 2, 0.3, 1.4, 1.0, 1.0, apbs_zmagic()) == 0.0)
