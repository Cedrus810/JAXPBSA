"""JAXPBSA 3.0 M10：粒子静电（计划 docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-m10.md）。

容差依据：experiments/2026-12-05_jaxpbsa3_m10/probe_m10.json（181 CPU fp64）。均取实测峰值 × 10：
- Ewald 参考：NaCl 立方胞 2.8e-16（α=0.5/0.8）、FCC 原胞（三斜）0、CsCl 5.6e-13、Wigner 1.3e-16；α 无关 3.8e-16。
  机器精度量级的几项统一放到 1e-14。
- 对 OpenMM 8.5.2（Reference，Ewald/PME tol 1e-8）：能量相对 5.2e-10，力绝对 7.5e-7 kcal/mol/Å。
- PME（α=0.65，r_c=5.5，K32 p8）对 Ewald 参考：能量相对 5.5e-8，力绝对 5.2e-5；NaCl 2×2×2 K24 p6 3.8e-8；
  FCC 原胞 3×3×3 K24 p6 5.8e-7。
- 晶胞导数对中心差分（δ=1e-4）：参考 7.8e-10、PME 1.7e-9（梯度量级 13）；Euler 关系（参考）6.6e-15；
  NaCl PME dE/dL 对解析 1.2e-6。
- 大盒极限 L=80 Å，真空表面项：Ewald − 开放边界 = −3.2e-5 kcal/mol。
"""
import math

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpbsa.constants import COULOMB_K
from jaxpbsa.particle import PME, Exclusions, cell_gradient, coulomb_open, ewald_reference

TOL_EXACT = 1e-14
TOL_CSCL = 6e-12
TOL_OMM_E, TOL_OMM_F = 6e-9, 8e-6
TOL_PME_E, TOL_PME_F = 6e-7, 6e-4
TOL_PME_NACL, TOL_PME_FCC = 4e-7, 6e-6
TOL_CELL_REF, TOL_CELL_PME = 8e-9, 2e-8
TOL_EULER_REF = 7e-14
TOL_NACL_DL = 1.2e-5
TOL_OPEN_LIMIT = 3.3e-4

A = 5.64
R0 = A / 2
E_NACL = -1.747564594633182 * COULOMB_K / R0
PRIM = np.array([[0, .5, .5], [.5, 0, .5], [.5, .5, 0]]) * A
TRI = np.array([[13.0, 0, 0], [3.0, 12.5, 0], [-2.0, 4.0, 12.0]])


def _nacl_conv():
    na = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]]) * A
    return np.vstack([na, na + [R0, 0, 0]]), np.r_[np.ones(4), -np.ones(4)], np.eye(3) * A


def _supercell(c, q, box, n):
    sh = np.array([[i, j, k] for i in range(n) for j in range(n) for k in range(n)]) @ box
    return (c[None] + sh[:, None]).reshape(-1, 3), np.tile(q, n ** 3), box * n


def _mi(d, box):
    s = d @ np.linalg.inv(box)
    return (s - np.round(s)) @ box


def _random_system(n_mol=12, seed=0, box=TRI, charged=0.0):
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < 2 * n_mol:
        s = rng.uniform(0, 1, 3) @ box
        d = rng.normal(size=3)
        p2 = s + d / np.linalg.norm(d) * rng.uniform(1.0, 1.5)
        if all(np.linalg.norm(_mi(p - s, box)) > 2.2 and np.linalg.norm(_mi(p - p2, box)) > 2.2 for p in pts):
            pts += [s, p2]
    q = rng.normal(0, 0.6, 2 * n_mol)
    q += (charged - q.sum()) / len(q)
    pairs = np.array([[2 * i, 2 * i + 1] for i in range(n_mol)])
    return np.array(pts), q, Exclusions.create(pairs, np.where(np.arange(n_mol) % 2 == 0, 0.0, 1 / 1.2))


def _ref(c, q, box, ex=None, alpha=0.3, n_images=3, k_max=12, **kw):
    return ewald_reference(c, q, box, alpha, n_images, k_max, ex, **kw)


def _rel(a, b):
    return abs(float(a) - float(b)) / abs(float(b))


def test_ewald_reference_lattice_constants():
    c, q, box = _nacl_conv()
    for al in (0.5, 0.8):
        assert _rel(_ref(c, q, box, alpha=al, k_max=8)["energy"] / 4, E_NACL) <= TOL_EXACT
    e = _ref(np.array([[0, 0, 0], [R0, 0, 0]]), np.array([1., -1.]), PRIM, alpha=0.8, n_images=4, k_max=8)
    assert _rel(e["energy"], E_NACL) <= TOL_EXACT
    acs = 4.11
    e = _ref(np.array([[0, 0, 0], [acs / 2] * 3]), np.array([1., -1.]), np.eye(3) * acs, alpha=0.8, n_images=4, k_max=8)
    assert _rel(e["energy"], -1.762674773070 * COULOMB_K / (acs * math.sqrt(3) / 2)) <= TOL_CSCL
    L = 10.0
    e = _ref(np.zeros((1, 3)), np.ones(1), np.eye(3) * L, alpha=0.4, k_max=12)
    assert _rel(e["energy"], -2.837297479480620 * COULOMB_K / (2 * L)) <= TOL_EXACT


def test_ewald_reference_alpha_independent():
    for ch in (0.0, 1.3):
        c, q, ex = _random_system(charged=ch)
        es = [float(_ref(c, q, TRI, ex, alpha=al)["energy"]) for al in (0.25, 0.3, 0.35)]
        assert np.ptp(es) / abs(np.mean(es)) <= TOL_EXACT


@pytest.mark.parametrize("method,box", [("Ewald", np.diag(np.diag(TRI))), ("PME", TRI)])
def test_matches_openmm_with_exclusions_and_net_charge(method, box):
    mm = pytest.importorskip("openmm")
    from openmm import unit
    c, q, ex = _random_system(charged=1.3, box=box)
    sysm = mm.System()
    for _ in q:
        sysm.addParticle(1.0)
    sysm.setDefaultPeriodicBoxVectors(*[mm.Vec3(*(row / 10)) for row in box])
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(getattr(mm.NonbondedForce, method))
    nb.setCutoffDistance(0.6)
    nb.setEwaldErrorTolerance(1e-8)
    for qi in q:
        nb.addParticle(float(qi), 0.1, 0.0)
    for (i, j), s in zip(np.asarray(ex.pairs), np.asarray(ex.scale)):
        nb.addException(int(i), int(j), float(s * q[i] * q[j]), 0.1, 0.0)
    sysm.addForce(nb)
    ctx = mm.Context(sysm, mm.VerletIntegrator(1e-3), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions((c / 10).tolist())
    st = ctx.getState(getEnergy=True, getForces=True)
    e_omm = st.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
    f_omm = np.asarray(st.getForces(asNumpy=True).value_in_unit(unit.kilocalorie_per_mole / unit.angstrom))
    efn = lambda x: _ref(x, q, box, ex)["energy"]  # noqa: E731
    assert _rel(efn(jnp.asarray(c)), e_omm) <= TOL_OMM_E
    assert np.abs(-np.asarray(jax.grad(efn)(jnp.asarray(c))) - f_omm).max() <= TOL_OMM_F


def test_pme_matches_reference_energy_forces():
    c, q, ex = _random_system(charged=1.3)
    efn = lambda x: _ref(x, q, TRI, ex)["energy"]  # noqa: E731
    pm = PME((32,) * 3, alpha=0.65, cutoff=5.5, order=8)
    pf = lambda x: pm.energy(x, q, TRI, ex)["energy"]  # noqa: E731
    x = jnp.asarray(c)
    assert _rel(pf(x), efn(x)) <= TOL_PME_E
    assert np.abs(np.asarray(jax.grad(pf)(x)) - np.asarray(jax.grad(efn)(x))).max() <= TOL_PME_F
    o = pm.energy(c, q, TRI, ex)
    assert bool(o["cutoff_ok"]) and not bool(o["overflow"])


def test_pme_lattices():
    c2, q2, b2 = _supercell(*_nacl_conv(), 2)
    e = PME((24,) * 3, alpha=0.7, cutoff=5.6, order=6).energy(c2, q2, b2)
    assert _rel(e["energy"] / 32, E_NACL) <= TOL_PME_NACL
    cp, qp, bp = _supercell(np.array([[0, 0, 0], [R0, 0, 0]]), np.array([1., -1.]), PRIM, 3)
    e = PME((24,) * 3, alpha=0.75, cutoff=4.8, order=6).energy(cp, qp, bp)
    assert _rel(e["energy"] / 27, E_NACL) <= TOL_PME_FCC


def test_cell_gradient_vs_finite_difference():
    c, q, ex = _random_system()
    s = c @ np.linalg.inv(TRI)
    msk = ~((TRI == 0) & (np.arange(3)[None, :] > np.arange(3)[:, None]))
    fns = {"ref": (lambda x, b: _ref(x, q, b, ex)["energy"], TOL_CELL_REF),
           "pme": (lambda x, b: PME((32,) * 3, alpha=0.65, cutoff=5.5, order=6).energy(x, q, b, ex)["energy"],
                   TOL_CELL_PME)}
    for name, (fn, tol) in fns.items():
        g = cell_gradient(fn, c, TRI)
        gf = np.asarray(g["dE_dbox_frac"])
        d = 1e-4
        for a_ in range(3):
            for b_ in range(3):
                if not msk[a_, b_]:
                    continue
                bp, bm = TRI.copy(), TRI.copy()
                bp[a_, b_] += d
                bm[a_, b_] -= d
                num = (float(fn(jnp.asarray(s @ bp), jnp.asarray(bp)))
                       - float(fn(jnp.asarray(s @ bm), jnp.asarray(bm)))) / (2 * d)
                assert abs(gf[a_, b_] - num) <= tol, (name, a_, b_)
        if name == "ref":
            e0 = float(fn(jnp.asarray(c), jnp.asarray(TRI)))
            assert abs(np.trace(np.asarray(g["strain_derivative"])) + e0) / abs(e0) <= TOL_EULER_REF
    c2, q2, b2 = _supercell(*_nacl_conv(), 2)
    fn = lambda x, b: PME((24,) * 3, alpha=0.7, cutoff=5.6, order=6).energy(x, q2, b)["energy"]  # noqa: E731
    g = cell_gradient(fn, c2, b2)
    e0 = float(fn(jnp.asarray(c2), jnp.asarray(b2)))
    assert _rel(np.trace(np.asarray(g["dE_dbox_frac"])), -e0 / (2 * A)) <= TOL_NACL_DL


def test_overflow_is_reported_not_raised():
    c, q, ex = _random_system()
    o = PME((24,) * 3, alpha=0.65, cutoff=5.5, order=6, capacity=20).energy(c, q, TRI, ex)
    assert bool(o["overflow"]) and int(o["n_pairs"]) > 20 and np.isfinite(float(o["energy"]))
    o = PME((24,) * 3, alpha=0.65, cutoff=6.5, order=6).energy(c, q, TRI, ex)
    assert not bool(o["cutoff_ok"])


def test_open_boundary_direct_and_large_box_limit():
    rng = np.random.default_rng(7)
    c = rng.normal(0, 1.5, (6, 3))
    q = rng.normal(0, 0.6, 6)
    q -= q.mean()
    ex = Exclusions.create([[0, 1], [2, 3]], [0.0, 0.5])
    e_open = float(coulomb_open(c, q, ex))
    r = np.linalg.norm(c[:, None] - c[None], axis=-1) + np.eye(6)
    hand = 0.5 * np.sum(q[:, None] * q[None] / r * (1 - np.eye(6))) - (q[0] * q[1] / r[0, 1] + 0.5 * q[2] * q[3] / r[2, 3])
    assert _rel(e_open, COULOMB_K * hand) <= TOL_EXACT
    assert np.all(np.isfinite(np.asarray(jax.grad(lambda x: coulomb_open(x, q, ex))(jnp.asarray(c)))))
    L = 80.0
    e = _ref(c, q, np.eye(3) * L, ex, alpha=6.0 / L, n_images=2, k_max=10, surface_eps=1.0)
    assert abs(float(e["energy"]) - e_open) <= TOL_OPEN_LIMIT


def test_cell_list_matches_dense_and_reports_overflow():
    """单元格邻居表与稠密建表的对集合逐一一致（三斜盒，N=500）；格子容量不足、格数 < 3 时报告溢出。"""
    from jaxpbsa.particle import cell_neighbor_pairs, neighbor_pairs
    box = np.array([[40.0, 0, 0], [8.0, 38.0, 0], [-5.0, 9.0, 36.0]])
    c = np.random.default_rng(500).uniform(0, 1, (500, 3)) @ box
    pd, nd, od = neighbor_pairs(jnp.asarray(c), jnp.asarray(box), 9.0, 20000)
    pc, ncn, oc = cell_neighbor_pairs(jnp.asarray(c), box, 9.0, 20000)
    ps = lambda p, n: set(map(tuple, np.sort(np.asarray(p)[: int(n)], axis=1)))  # noqa: E731
    assert not bool(od) and not bool(oc) and int(nd) == int(ncn) and ps(pd, nd) == ps(pc, ncn)
    assert bool(cell_neighbor_pairs(jnp.asarray(c), box, 9.0, 20000, 2)[2])
    assert bool(cell_neighbor_pairs(jnp.asarray(c[:50] / 2), np.eye(3) * 20, 9.0, 2000)[2])
