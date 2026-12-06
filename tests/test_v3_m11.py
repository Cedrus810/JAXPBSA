"""JAXPBSA 3.0 M11：QEq、诱导偶极、联合块（计划 docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-m11.md）。

容差依据：experiments/2026-12-05_jaxpbsa3_m11/probe_m11.json（181 CPU fp64）。均取实测峰值 × 10：
- 解析（两位点 QEq、单原子 μ = αE、Applequist 轴向对）相对误差 ≤ 8.5e-16 → 统一 1e-14。
- 稠密 KKT vs 投影 CG：z 差 ≤ 1.04e-13（量级 0.27）；约束误差 ≤ 2.5e-16 → 1e-14；组内电负性极差 4.3e-11；K 非对称 4.3e-17。
- 互易 k·∂μ*/∂χ + (∂q*/∂E)ᵀ：5.4e-14。
- 微分（3 分子 9 位点，tol 1e-13）：包络 vs 隐式 grad 2.0e-13；力 vs 中心差分 δ=1e-5 3.2e-9；dE/dQ vs λ 9.4e-13；
  dE/dQ vs 差分 3.8e-9；jvp/vjp 5.9e-13；ż vs 差分 8.2e-11；HVP vs 力差分 9.1e-9；Hessian 非对称 1.06e-15。
- PB 联合（33³ h=0.5，PCG 1e-12）：q vs 稠密 (H + K_rf) 4.2e-14；能量相对 3.1e-14；力 vs 差分 δ=1e-4 1.5e-7。
"""
import os

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpbsa.constants import COULOMB_K as K
from jaxpbsa.engine.result import CONVERGED, UNSTABLE
from jaxpbsa.polarization import (PolModel, PolParams, functional, implicit_solve, kernel, make_energy,
                                  make_energy_force, make_qeq_pb, solve, solve_dense)

TOL_EXACT = 1e-14
TOL_DZ = 1.1e-12
TOL_EN_SPREAD = 5e-10
TOL_RECIP = 6e-13
TOL_ENV = 2e-12
TOL_FD_F, TOL_FD_Q, TOL_FD_Z, TOL_FD_H = 3.2e-8, 4e-8, 8.2e-10, 1e-7
TOL_LAMBDA, TOL_JVP, TOL_HSYM = 1e-11, 6e-12, 1.1e-14
TOL_PB_Q, TOL_PB_E, TOL_PB_F = 4.3e-13, 3.2e-13, 1.6e-6

O_PAR = dict(chi=200.0, eta=600.0, sigma=0.8, alpha=0.84)
H_PAR = dict(chi=110.0, eta=550.0, sigma=0.6, alpha=0.50)


def _water(rng):
    th = np.deg2rad(104.52)
    m = np.array([[0, 0, 0], [0.9572, 0, 0], [0.9572 * np.cos(th), 0.9572 * np.sin(th), 0]])
    qm, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return m @ qm.T


def _cluster(n_mol, seed, radius=None):
    rng = np.random.default_rng(seed)
    radius = radius if radius is not None else 1.6 * n_mol ** (1 / 3) + 1.0
    centers = []
    while len(centers) < n_mol:
        c = rng.uniform(-radius, radius, 3)
        if np.linalg.norm(c) < radius and all(np.linalg.norm(c - x) > 2.8 for x in centers):
            centers.append(c)
    coords = np.concatenate([_water(rng) + c for c in centers])
    kind = np.tile([0, 1, 1], n_mol)
    par = {k: np.where(kind == 0, O_PAR[k], H_PAR[k]) for k in O_PAR}
    return coords, tuple(np.repeat(np.arange(n_mol), 3).tolist()), par


def _params(par, n, **kw):
    return PolParams.create(n, chi=par["chi"], eta=par["eta"], sigma=par["sigma"], alpha=par["alpha"], **kw)


def test_analytic_two_site_qeq_and_applequist():
    c = np.array([[0, 0, 0], [1.3, 0, 0]])
    for damp in ("gaussian", "none"):
        p = PolParams.create(2, chi=[200.0, 110.0], eta=[350.0, 300.0], sigma=[0.8, 0.6])
        phi = float(kernel(jnp.asarray(1.3), jnp.sqrt(0.8 ** 2 + 0.6 ** 2), damp == "gaussian")[0])
        qa = -90.0 / (650.0 - 2 * K * phi)
        r = solve(PolModel(charges=True, damping=damp), c, p, jnp.zeros(1), tol=1e-13)
        assert int(r.status) == CONVERGED and abs(float(r.z[0]) - qa) / abs(qa) <= TOL_EXACT
    m = PolModel(charges=False, dipoles=True, damping="none")
    e = np.array([[0.01, -0.02, 0.03]])
    r = solve(m, np.zeros((1, 3)), PolParams.create(1, alpha=1.3, e_ext=e), None, tol=1e-13)
    assert np.abs(np.asarray(r.z) - 1.3 * e[0]).max() / 0.039 <= TOL_EXACT
    for rr in (2.0, 1.5):
        p = PolParams.create(2, alpha=1.0, e_ext=np.array([[0.02, 0, 0], [0.02, 0, 0]]))
        r = solve(m, np.array([[0, 0, 0], [rr, 0, 0]]), p, None, tol=1e-13)
        ana = 0.02 / (1 - 2 / rr ** 3)
        assert abs(float(r.z[0]) - ana) / ana <= TOL_EXACT


@pytest.mark.parametrize("charges,dipoles", [(True, False), (False, True), (True, True)])
def test_dense_kkt_matches_projected_cg(charges, dipoles):
    coords, groups, par = _cluster(8, seed=1)
    n = len(coords)
    m = PolModel(charges, dipoles, "gaussian", groups)
    rng = np.random.default_rng(2)
    p = _params(par, n, e_ext=rng.normal(0, 0.01, (n, 3)), v_ext=rng.normal(0, 5.0, n))
    Q = jnp.zeros(8)
    d = solve_dense(m, coords, p, Q)
    r = solve(m, coords, p, Q, tol=1e-12)
    z = np.asarray(r.z)
    assert int(r.status) == CONVERGED
    assert np.abs(z - d["z"]).max() <= TOL_DZ
    assert d["constraint_error"] <= TOL_EXACT and d["min_reduced_eig"] > 0
    assert np.abs(d["K"] - d["K"].T).max() / np.abs(d["K"]).max() <= TOL_EXACT
    if charges:
        assert np.abs(z[:n].reshape(8, 3).sum(1)).max() <= TOL_EXACT  # 分子各自中性，无分子间电荷转移
        gq = (d["K"] @ z + d["b"])[:n].reshape(8, 3)
        assert np.ptp(gq, axis=1).max() <= TOL_EN_SPREAD  # 组内电负性均衡


def test_instability_is_reported():
    c = np.array([[0, 0, 0], [1.1, 0, 0]])  # r³ = 1.331 < 2α
    p = PolParams.create(2, alpha=1.0, sigma=0.7, e_ext=np.array([[0.02, 0, 0], [0.02, 0, 0]]))
    m = PolModel(False, True, "none")
    r = solve(m, c, p, None, tol=1e-12)
    assert int(r.status) == UNSTABLE and not bool(r.grad_valid)
    assert solve_dense(m, c, p, None)["min_reduced_eig"] < 0
    m = PolModel(False, True, "gaussian")
    assert int(solve(m, c, p, None, tol=1e-12).status) == CONVERGED
    assert solve_dense(m, c, p, None)["min_reduced_eig"] > 0
    coords, groups, par = _cluster(4, seed=3)
    m = PolModel(True, False, "gaussian", groups)
    p = _params({**par, "eta": par["eta"] * 0.1}, len(coords))
    assert int(solve(m, coords, p, jnp.zeros(4), tol=1e-12).status) == UNSTABLE
    assert solve_dense(m, coords, p, jnp.zeros(4))["min_reduced_eig"] < 0


def test_charge_dipole_reciprocity():
    coords, groups, par = _cluster(4, seed=4)
    n = len(coords)
    m = PolModel(True, True, "gaussian", groups)
    p0 = _params(par, n)
    c = jnp.asarray(coords)
    dq_de = np.asarray(jax.jacobian(lambda e: implicit_solve(m, c, p0._replace(e_ext=e), jnp.zeros(4), tol=1e-13)
                                    .z[:n])(p0.e_ext)).reshape(n, 3 * n)
    dmu_dchi = np.asarray(jax.jacobian(lambda x: implicit_solve(m, c, p0._replace(chi=x), jnp.zeros(4), tol=1e-13)
                                       .z[n:])(p0.chi))
    assert np.abs(K * dmu_dchi + dq_de.T).max() <= TOL_RECIP


@pytest.mark.parametrize("dipoles", [False, True])
def test_derivatives(dipoles):
    coords, groups, par = _cluster(3, seed=5)
    n = len(coords)
    m = PolModel(True, dipoles, "gaussian", groups)
    p = _params(par, n, e_ext=np.random.default_rng(6).normal(0, 0.01, (n, 3)))
    Q = jnp.asarray([0.0, 0.3, -0.1])
    c = jnp.asarray(coords)
    out = make_energy_force(m, tol=1e-13)(c, p, Q)
    en = make_energy(m, tol=1e-13)
    g = jax.grad(en)(c, p, Q)
    assert np.abs(np.asarray(out["forces"]) + np.asarray(g)).max() <= TOL_ENV
    d = 1e-5
    for i, a in ((0, 0), (4, 2), (8, 1)):
        cp, cm = coords.copy(), coords.copy()
        cp[i, a] += d
        cm[i, a] -= d
        num = -(float(en(jnp.asarray(cp), p, Q)) - float(en(jnp.asarray(cm), p, Q))) / (2 * d)
        assert abs(num - float(out["forces"][i, a])) <= TOL_FD_F
    gQ = np.asarray(jax.grad(en, argnums=2)(c, p, Q))
    assert np.abs(gQ - np.asarray(out["lambda"])).max() <= TOL_LAMBDA
    numQ = (float(en(c, p, Q.at[1].add(d))) - float(en(c, p, Q.at[1].add(-d)))) / (2 * d)
    assert abs(numQ - gQ[1]) <= TOL_FD_Q
    t = jnp.asarray(np.random.default_rng(7).normal(size=(n, 3)))
    zf = lambda x: implicit_solve(m, x, p, Q, tol=1e-13).z  # noqa: E731
    _, zdot = jax.jvp(zf, (c,), (t,))
    wv = jnp.asarray(np.random.default_rng(8).normal(size=zdot.shape))
    a1 = float(jnp.dot(wv, zdot))
    assert abs(a1 - float(jnp.sum(jax.grad(lambda x: jnp.dot(wv, zf(x)))(c) * t))) / abs(a1) <= TOL_JVP
    assert np.abs((np.asarray(zf(c + d * t)) - np.asarray(zf(c - d * t))) / (2 * d) - np.asarray(zdot)).max() <= TOL_FD_Z
    gfn = jax.grad(en)
    _, hv = jax.jvp(lambda x: gfn(x, p, Q), (c,), (t,))
    hfd = (np.asarray(gfn(c + d * t, p, Q)) - np.asarray(gfn(c - d * t, p, Q))) / (2 * d)
    assert np.abs(hfd - np.asarray(hv)).max() <= TOL_FD_H
    H = np.asarray(jax.hessian(lambda x: en(x, p, Q))(c)).reshape(3 * n, 3 * n)
    assert np.abs(H - H.T).max() / np.abs(H).max() <= TOL_HSYM


def test_qeq_in_linear_pb():
    from jaxpbsa.functional import LinearSalt, PBModel
    from jaxpbsa.pb.grid import GridSpec
    from jaxpbsa.pb.single_state import SolveConfig
    from jaxpbsa.response import ResponseOperator

    coords, groups, par = _cluster(2, seed=9, radius=2.5)
    coords = coords - coords.mean(0)
    n = len(coords)
    radii = np.where(np.arange(n) % 3 == 0, 1.6, 1.1)
    grid = GridSpec((-8., -8., -8.), (33, 33, 33), 0.5)
    cfg = SolveConfig(tol=1e-12, max_iter=20000)
    pbm = PBModel(eps_in=1.0, electrolyte=LinearSalt(0.15), boundary="sdh")
    m = PolModel(True, False, "gaussian", groups)
    p = _params(par, n)
    Q = jnp.zeros(2)
    fn = make_qeq_pb(m, pbm, grid, float(radii.max()), cfg, tol=1e-12)
    out = fn(jnp.asarray(coords), jnp.asarray(radii), p, Q)
    assert int(out["status"]) == CONVERGED and bool(out["grad_valid"]) and bool(out["consistent_dielectric"])
    krf, ok = ResponseOperator(pbm, grid, float(radii.max()), coords, radii, cfg).dense(block=n)
    d = solve_dense(m, coords, p, Q)
    kt = d["K"] + 0.5 * (np.asarray(krf) + np.asarray(krf).T)
    a = np.block([[kt, d["C"].T], [d["C"], np.zeros((2, 2))]])
    q_ref = np.linalg.solve(a, np.concatenate([-d["b"], np.zeros(2)]))[:n]
    e_ref = 0.5 * q_ref @ kt @ q_ref + d["b"] @ q_ref + float(functional(m, jnp.zeros(n), jnp.asarray(coords), p))
    assert np.abs(np.asarray(out["q"]) - q_ref).max() <= TOL_PB_Q
    assert abs(float(out["energy"]) - e_ref) / abs(e_ref) <= TOL_PB_E
    dd = 1e-4
    for i, ax in ((0, 0), (4, 1)):
        cp, cm = coords.copy(), coords.copy()
        cp[i, ax] += dd
        cm[i, ax] -= dd
        num = -(float(fn(jnp.asarray(cp), jnp.asarray(radii), p, Q)["energy"])
                - float(fn(jnp.asarray(cm), jnp.asarray(radii), p, Q)["energy"])) / (2 * dd)
        assert abs(num - float(out["forces"][i, ax])) <= TOL_PB_F


def test_thole_damping():
    """Thole（AMOEBA 式）：φ 导出的 T 块 = 显式 (3λ5 r̂r̂ − λ3 I)/r³；轴向对解析；近距对稳定；互易。
    probe_thole.json：T 块 1.0e-15、解析 1.5e-16 → 1e-14；互易 6.9e-14 → 7e-13。"""
    a = 0.39
    rng = np.random.default_rng(0)
    c = rng.uniform(-2, 2, (4, 3))
    al = rng.uniform(0.5, 1.5, 4)
    m = PolModel(False, True, "none", dipole_damping="thole", thole_a=a)
    kd = solve_dense(m, c, PolParams.create(4, alpha=al), None)["K"]
    for i in range(4):
        for j in range(4):
            if i != j:
                d = c[i] - c[j]
                r = np.linalg.norm(d)
                x = a * r ** 3 / np.sqrt(al[i] * al[j])
                l3, l5 = 1 - np.exp(-x), 1 - (1 + x) * np.exp(-x)
                t = (3 * l5 * np.outer(d, d) / r ** 2 - l3 * np.eye(3)) / r ** 3
                assert np.abs(kd[3 * i:3 * i + 3, 3 * j:3 * j + 3] + K * t).max() / (K * np.abs(t).max()) <= TOL_EXACT
    p = PolParams.create(2, alpha=1.0, e_ext=np.array([[0.02, 0, 0], [0.02, 0, 0]]))
    cc = np.array([[0, 0, 0], [1.1, 0, 0]])
    r = solve(m, cc, p, None, tol=1e-13)
    x = a * 1.1 ** 3
    tpar = (3 * (1 - (1 + x) * np.exp(-x)) - (1 - np.exp(-x))) / 1.1 ** 3
    assert int(r.status) == CONVERGED and abs(float(r.z[0]) - 0.02 / (1 - tpar)) / 0.02 <= TOL_EXACT
    assert solve_dense(m, cc, p, None)["min_reduced_eig"] > 0  # 同几何点偶极为负（test_instability_is_reported）
    coords, groups, par = _cluster(4, seed=4)
    n = len(coords)
    mt = PolModel(True, True, "gaussian", groups, dipole_damping="thole")
    p0 = _params(par, n)
    c0 = jnp.asarray(coords)
    dq_de = np.asarray(jax.jacobian(lambda e: implicit_solve(mt, c0, p0._replace(e_ext=e), jnp.zeros(4), tol=1e-13)
                                    .z[:n])(p0.e_ext)).reshape(n, 3 * n)
    dmu_dchi = np.asarray(jax.jacobian(lambda x_: implicit_solve(mt, c0, p0._replace(chi=x_), jnp.zeros(4), tol=1e-13)
                                       .z[n:])(p0.chi))
    assert np.abs(K * dmu_dchi + dq_de.T).max() <= 7e-13


def test_periodic_qeq():
    """周期 QEq（PME + 高斯近程修正）vs 稠密 Ewald 参考；力 vs 差分；大盒真空极限 → 开放边界 QEq。
    probe_periodic_qeq.json（K48 p8）：dq 9.6e-9、dF 3.8e-6、力差分 2.3e-9、L=45 Å 真空极限 9.9e-7 → × 10。"""
    from jaxpbsa.particle import PME
    from jaxpbsa.polarization import PeriodicQEq
    coords, groups, par = _cluster(6, seed=11)
    coords = coords - coords.mean(0)
    n = len(coords)
    m = PolModel(True, False, "gaussian", groups)
    p = PolParams.create(n, chi=par["chi"], eta=par["eta"], sigma=par["sigma"])
    q0 = jnp.zeros(6)
    tri = np.array([[14.0, 0, 0], [3.0, 13.5, 0], [-2.0, 4.0, 13.0]])
    cb = coords + tri.sum(0) / 2
    ref = PeriodicQEq(m, coulomb="ewald_reference", alpha=0.6, cutoff=6.0, n_images=3, k_max=12, tol=1e-13)
    dref = ref.dense_reference(cb, tri, p, q0)
    rref = ref.energy_and_forces(cb, tri, p, q0)
    assert np.abs(np.asarray(rref["q"]) - dref["q"]).max() <= TOL_EXACT
    pq = PeriodicQEq(m, PME((48,) * 3, alpha=0.6, cutoff=6.0, order=8), tol=1e-13)
    r = pq.energy_and_forces(cb, tri, p, q0)
    assert int(r["status"]) == CONVERGED and not bool(r["overflow"])
    assert np.abs(np.asarray(r["q"]) - dref["q"]).max() <= 1e-7
    assert np.abs(np.asarray(r["forces"]) - np.asarray(rref["forces"])).max() <= 4e-5
    assert np.abs(np.asarray(r["q"]).reshape(6, 3).sum(1)).max() <= TOL_EXACT
    cp, cm = cb.copy(), cb.copy()
    cp[5, 1] += 1e-5
    cm[5, 1] -= 1e-5
    num = -(float(pq.energy_and_forces(cp, tri, p, q0)["energy"]) - float(pq.energy_and_forces(cm, tri, p, q0)["energy"])) / 2e-5
    assert abs(num - float(r["forces"][5, 1])) <= 2.3e-8
    q_open = np.asarray(solve(m, coords, p, q0, tol=1e-13).z)
    pr = PeriodicQEq(m, coulomb="ewald_reference", alpha=6.0 / 45.0 * 1.2, cutoff=8.0, n_images=2, k_max=12, tol=1e-13,
                     surface_eps=1.0)
    assert np.abs(np.asarray(pr.energy_and_forces(coords + 22.5, np.eye(3) * 45.0, p, q0)["q"]) - q_open).max() <= 1e-5


def test_periodic_qeq_implicit():
    """周期 QEq 隐式版（PME）：能量/电荷 = 包络版，梯度 = 包络力/晶胞导数，dq*/dR、dq*/dbox、HVP vs 差分。
    experiments/2026-12-06_jaxpbsa3_tails/probe_periodic_qeq_implicit.json（PME 行）：梯度 7.1e-15、晶胞 9.5e-18、
    dq/dR 3.4e-10（量级 0.30）、dq/dbox 7.5e-12、组和 1.1e-16、HVP 3.0e-8（量级 12.5）→ × 10。"""
    from jaxpbsa.particle import PME
    from jaxpbsa.polarization import PeriodicQEq
    coords, groups, par = _cluster(6, seed=11)
    coords = coords - coords.mean(0)
    n = len(coords)
    m = PolModel(True, False, "gaussian", groups)
    p = PolParams.create(n, chi=par["chi"], eta=par["eta"], sigma=par["sigma"])
    q0 = jnp.zeros(6)
    tri = np.array([[14.0, 0, 0], [3.0, 13.5, 0], [-2.0, 4.0, 13.0]])
    cb = coords + tri.sum(0) / 2
    pq = PeriodicQEq(m, PME((48,) * 3, alpha=0.6, cutoff=6.0, order=8), tol=1e-13)
    env = pq.energy_and_forces(cb, tri, p, q0)
    fe = pq.make_energy()
    c, b = jnp.asarray(cb), jnp.asarray(tri)
    e, q, st = fe(c, b, p, q0)
    assert int(st) == CONVERGED and float(e) == float(env["energy"]) and np.array_equal(np.asarray(q), np.asarray(env["q"]))
    gc, gb = jax.grad(lambda cc, bb: fe(cc, bb, p, q0)[0], argnums=(0, 1))(c, b)
    assert float(jnp.abs(gc + env["forces"]).max()) <= 7.1e-14
    assert float(jnp.abs(gb - env["dE_dbox_cart"]).max()) <= 9.5e-17
    v = np.random.default_rng(3).standard_normal(c.shape)
    vb = np.array([[0.3, 0, 0], [0.1, -0.2, 0], [0.05, 0.1, 0.25]])
    _, dq = jax.jvp(lambda cc: fe(cc, b, p, q0)[1], (c,), (jnp.asarray(v),))
    _, dqb = jax.jvp(lambda bb: fe(c, bb, p, q0)[1], (b,), (jnp.asarray(vb),))
    _, hv = jax.jvp(jax.grad(lambda cc: fe(cc, b, p, q0)[0]), (c,), (jnp.asarray(v),))
    h = 1e-5
    rp, rm = pq.energy_and_forces(cb + h * v, tri, p, q0), pq.energy_and_forces(cb - h * v, tri, p, q0)
    assert np.abs(np.asarray(dq) - (np.asarray(rp["q"]) - np.asarray(rm["q"])) / (2 * h)).max() <= 3.4e-9
    assert np.abs(np.asarray(hv) + (np.asarray(rp["forces"]) - np.asarray(rm["forces"])) / (2 * h)).max() <= 3.0e-7
    assert np.abs(np.asarray(dq).reshape(6, 3).sum(1)).max() <= 1.1e-15
    fdb = (np.asarray(pq.energy_and_forces(cb, tri + h * vb, p, q0)["q"])
           - np.asarray(pq.energy_and_forces(cb, tri - h * vb, p, q0)["q"])) / (2 * h)
    assert np.abs(np.asarray(dqb) - fdb).max() <= 7.5e-11


@pytest.mark.skipif(not os.environ.get("JAXPBSA_SLOW"), reason="慢测试（约 20 分钟，181 CPU）：设 JAXPBSA_SLOW=1 运行")
def test_qeq_pb_implicit_derivatives():
    """QEq + 线性 PB 隐式版：能量/电荷 = 包络版；dq*/dR vs 差分。
    probe_qeq_pb_implicit.json：能量 1.1e-14、dq/dR 1.0e-10（量级 0.044）→ × 10。"""
    from jaxpbsa.functional import LinearSalt, PBModel
    from jaxpbsa.pb.grid import GridSpec
    from jaxpbsa.pb.single_state import SolveConfig
    from jaxpbsa.polarization.pb_coupling import make_qeq_pb_implicit
    coords, groups, par = _cluster(1, seed=9, radius=1.0)
    coords = coords - coords.mean(0)
    n = len(coords)
    radii = jnp.asarray(np.where(np.arange(n) % 3 == 0, 1.6, 1.1))
    grid = GridSpec((-8., -8., -8.), (33, 33, 33), 0.5)
    cfg = SolveConfig(tol=1e-12, max_iter=20000, use_mg=True)
    pbm = PBModel(eps_in=1.0, electrolyte=LinearSalt(0.15), boundary="sdh")
    m = PolModel(True, False, "gaussian", groups)
    p = _params(par, n)
    q0 = jnp.asarray([0.2])
    c = jnp.asarray(coords)
    env = make_qeq_pb(m, pbm, grid, 1.6, cfg, tol=1e-12)(c, radii, p, q0)
    imp = make_qeq_pb_implicit(m, pbm, grid, 1.6, cfg, tol=1e-12)
    e, q, st = imp(c, radii, p, q0)
    assert int(st) == CONVERGED and abs(float(e) - float(env["energy"])) <= 1.1e-13
    t = jnp.asarray(np.random.default_rng(0).normal(size=c.shape))
    _, qdot = jax.jvp(lambda x: imp(x, radii, p, q0)[1], (c,), (t,))
    qfd = (np.asarray(imp(c + 1e-5 * t, radii, p, q0)[1]) - np.asarray(imp(c - 1e-5 * t, radii, p, q0)[1])) / 2e-5
    assert np.abs(np.asarray(qdot) - qfd).max() <= 1e-9
