"""M11 实测（计划 docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-m11.md §4–§5）。181 CPU fp64。输出 probe_m11.json。"""
import json
import os
import sys
import time

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import cluster  # noqa: E402

from jaxpbsa.constants import COULOMB_K  # noqa: E402
from jaxpbsa.engine.result import STATUS_NAMES  # noqa: E402
from jaxpbsa.polarization import (PolModel, PolParams, functional, implicit_solve, kernel, make_energy,  # noqa: E402
                                  make_energy_force, make_qeq_pb, solve, solve_dense)

OUT = {}
K = COULOMB_K


def log(*a):
    print(*a, flush=True)


def params(par, n, **kw):
    return PolParams.create(n, chi=par["chi"], eta=par["eta"], sigma=par["sigma"], alpha=par["alpha"], **kw)


def part_a():
    o = {}
    # 两位点 QEq
    c = np.array([[0, 0, 0], [1.3, 0, 0]])
    for damp in ("gaussian", "none"):
        m = PolModel(charges=True, damping=damp)
        p = PolParams.create(2, chi=[200.0, 110.0], eta=[350.0, 300.0], sigma=[0.8, 0.6])
        phi = float(kernel(jnp.asarray(1.3), jnp.sqrt(0.8 ** 2 + 0.6 ** 2), damp == "gaussian")[0])
        qa = -(200.0 - 110.0) / (650.0 - 2 * K * phi)
        r = solve(m, c, p, jnp.zeros(1), tol=1e-13)
        o[f"qeq2_{damp}"] = {"q_analytic": qa, "q": float(r.z[0]), "rel": abs(float(r.z[0]) - qa) / abs(qa),
                             "status": STATUS_NAMES[int(r.status)]}
    # 单原子 μ = αE；两原子轴向 Applequist（点偶极）
    m = PolModel(charges=False, dipoles=True, damping="none")
    e = np.array([[0.01, -0.02, 0.03]])
    r = solve(m, np.zeros((1, 3)), PolParams.create(1, alpha=1.3, e_ext=e), None, tol=1e-13)
    o["single_dipole_rel"] = float(np.abs(np.asarray(r.z) - 1.3 * e[0]).max() / np.abs(1.3 * e[0]).max())
    for rr, al in ((2.0, 1.0), (1.5, 1.0)):
        c = np.array([[0, 0, 0], [rr, 0, 0]])
        p = PolParams.create(2, alpha=al, e_ext=np.array([[0.02, 0, 0], [0.02, 0, 0]]))
        r = solve(m, c, p, None, tol=1e-13)
        ana = al * 0.02 / (1 - 2 * al / rr ** 3)
        d = solve_dense(m, c, p, None)
        o[f"applequist_r{rr}"] = {"mu_x": float(r.z[0]), "analytic": ana, "rel": abs(float(r.z[0]) - ana) / abs(ana),
                                  "status": STATUS_NAMES[int(r.status)], "dense_min_reduced_eig": d["min_reduced_eig"],
                                  "analytic_min_eig_over_k": 1 / al - 2 / rr ** 3}
    return o


def part_b():
    o = {}
    coords, groups, par = cluster(8, seed=1)
    n = len(coords)
    for tag, m in (("qeq", PolModel(True, False, "gaussian", groups)),
                   ("dipoles", PolModel(False, True, "gaussian", groups)),
                   ("qeq_dipoles", PolModel(True, True, "gaussian", groups))):
        rng = np.random.default_rng(2)
        p = params(par, n, e_ext=rng.normal(0, 0.01, (n, 3)), v_ext=rng.normal(0, 5.0, n))
        Q = jnp.zeros(8)
        d = solve_dense(m, coords, p, Q)
        r = solve(m, coords, p, Q, tol=1e-12)
        zc = np.asarray(r.z)
        row = {"n_sites": n, "n_unknowns": len(zc), "status": STATUS_NAMES[int(r.status)], "iters": int(r.iterations),
               "max_abs_dz": float(np.abs(zc - d["z"]).max()), "max_abs_z": float(np.abs(d["z"]).max()),
               "dense_kkt_residual": d["kkt_residual"], "dense_constraint_error": d["constraint_error"],
               "dense_min_reduced_eig": d["min_reduced_eig"],
               "rel_energy": abs(float(functional(m, r.z, jnp.asarray(coords), p)) - d["energy"]) / abs(d["energy"]),
               "K_asym": float(np.abs(d["K"] - d["K"].T).max() / np.abs(d["K"]).max())}
        if m.charges:
            grad = d["K"] @ zc + d["b"]
            gq = grad[:n].reshape(8, 3)
            row["cg_group_charge_error"] = float(np.abs(zc[:n].reshape(8, 3).sum(1)).max())
            row["cg_electronegativity_spread"] = float(np.ptp(gq, axis=1).max())
        o[tag] = row
    return o


def part_c():
    o = {}
    c = np.array([[0, 0, 0], [1.1, 0, 0]])  # r³ = 1.331 < 2α；r = 1 时垂直模式本征值恰为 0
    for damp in ("none", "gaussian"):
        m = PolModel(False, True, damp)
        p = PolParams.create(2, alpha=1.0, sigma=0.7, e_ext=np.array([[0.02, 0, 0], [0.02, 0, 0]]))
        r = solve(m, c, p, None, tol=1e-12)
        o[f"dipole_pair_r1.1_alpha1_{damp}"] = {"status": STATUS_NAMES[int(r.status)], "iters": int(r.iterations),
                                              "dense_min_reduced_eig": solve_dense(m, c, p, None)["min_reduced_eig"]}
    coords, groups, par = cluster(4, seed=3)
    n = len(coords)
    m = PolModel(True, False, "gaussian", groups)
    for scale in (1.0, 0.1):
        p = params({**par, "eta": par["eta"] * scale}, n)
        r = solve(m, coords, p, jnp.zeros(4), tol=1e-12)
        o[f"qeq_eta_x{scale}"] = {"status": STATUS_NAMES[int(r.status)], "iters": int(r.iterations),
                                  "dense_min_reduced_eig": solve_dense(m, coords, p, jnp.zeros(4))["min_reduced_eig"]}
    return o


def part_d():
    coords, groups, par = cluster(4, seed=4)
    n = len(coords)
    m = PolModel(True, True, "gaussian", groups)
    p0 = params(par, n)
    c = jnp.asarray(coords)

    def q_of_e(e):
        return implicit_solve(m, c, p0._replace(e_ext=e), jnp.zeros(4), tol=1e-13).z[:n]

    def mu_of_chi(chi):
        return implicit_solve(m, c, p0._replace(chi=chi), jnp.zeros(4), tol=1e-13).z[n:]

    dq_de = np.asarray(jax.jacobian(q_of_e)(p0.e_ext)).reshape(n, 3 * n)
    dmu_dchi = np.asarray(jax.jacobian(mu_of_chi)(p0.chi))  # [3n, n]
    # F 含 χᵀq 与 −kμᵀE：∂μ*/∂χ = −K⁻¹ 的 (μ,q) 块，∂q*/∂E = +k K⁻¹ 的 (q,μ) 块 ⇒ k·∂μ/∂χ = −(∂q/∂E)ᵀ
    err = np.abs(K * dmu_dchi + dq_de.T).max()
    return {"reciprocity_max_abs": float(err), "max_abs": float(np.abs(dq_de).max())}


def part_e():
    coords, groups, par = cluster(3, seed=5)
    n = len(coords)
    o = {}
    for tag, m in (("qeq", PolModel(True, False, "gaussian", groups)),
                   ("qeq_dipoles", PolModel(True, True, "gaussian", groups))):
        rng = np.random.default_rng(6)
        p = params(par, n, e_ext=rng.normal(0, 0.01, (n, 3)))
        Q = jnp.asarray([0.0, 0.3, -0.1])
        c = jnp.asarray(coords)
        ef = make_energy_force(m, tol=1e-13)
        en = make_energy(m, tol=1e-13)
        out = ef(c, p, Q)
        g_imp = jax.grad(en)(c, p, Q)
        row = {"status": STATUS_NAMES[int(out["status"])],
               "envelope_vs_implicit_grad": float(np.abs(np.asarray(out["forces"]) + np.asarray(g_imp)).max()),
               "max_abs_force": float(np.abs(np.asarray(out["forces"])).max())}
        d = 1e-5
        num = np.zeros((n, 3))
        for i in range(n):
            for a in range(3):
                cp, cm = coords.copy(), coords.copy()
                cp[i, a] += d
                cm[i, a] -= d
                num[i, a] = -(float(en(jnp.asarray(cp), p, Q)) - float(en(jnp.asarray(cm), p, Q))) / (2 * d)
        row["force_vs_fd"] = float(np.abs(num - np.asarray(out["forces"])).max())
        # dE/dQ = λ
        gQ = jax.grad(en, argnums=2)(c, p, Q)
        row["dE_dQ_vs_lambda"] = float(np.abs(np.asarray(gQ) - np.asarray(out["lambda"])).max())
        numQ = np.array([(float(en(c, p, Q.at[g].add(d))) - float(en(c, p, Q.at[g].add(-d)))) / (2 * d) for g in range(3)])
        row["dE_dQ_vs_fd"] = float(np.abs(numQ - np.asarray(gQ)).max())
        # dq/dx：jvp vs grad vs fd
        t = jnp.asarray(np.random.default_rng(7).normal(size=(n, 3)))
        zf = lambda x: implicit_solve(m, x, p, Q, tol=1e-13).z  # noqa: E731
        _, zdot = jax.jvp(zf, (c,), (t,))
        wv = jnp.asarray(np.random.default_rng(8).normal(size=zdot.shape))
        vjp = jax.grad(lambda x: jnp.dot(wv, zf(x)))(c)
        row["jvp_vs_vjp"] = abs(float(jnp.dot(wv, zdot)) - float(jnp.sum(vjp * t))) / abs(float(jnp.dot(wv, zdot)))
        zfd = (np.asarray(zf(c + d * t)) - np.asarray(zf(c - d * t))) / (2 * d)
        row["dz_vs_fd"] = float(np.abs(zfd - np.asarray(zdot)).max())
        row["max_abs_dz"] = float(np.abs(np.asarray(zdot)).max())
        # HVP vs 力差分；Hessian 对称
        gfn = jax.grad(en)
        _, hv = jax.jvp(lambda x: gfn(x, p, Q), (c,), (t,))
        hfd = (np.asarray(gfn(c + d * t, p, Q)) - np.asarray(gfn(c - d * t, p, Q))) / (2 * d)
        row["hvp_vs_fd"] = float(np.abs(hfd - np.asarray(hv)).max())
        row["max_abs_hvp"] = float(np.abs(np.asarray(hv)).max())
        H = np.asarray(jax.hessian(lambda x: en(x, p, Q))(c)).reshape(3 * n, 3 * n)
        row["hessian_asym"] = float(np.abs(H - H.T).max() / np.abs(H).max())
        o[tag] = row
    return o


def part_f():
    from jaxpbsa.functional import LinearSalt, PBModel
    from jaxpbsa.pb.grid import GridSpec
    from jaxpbsa.pb.single_state import SolveConfig
    from jaxpbsa.response import ResponseOperator

    coords, groups, par = cluster(2, seed=9, radius=2.5)
    coords = coords - coords.mean(0)
    n = len(coords)
    radii = np.where(np.arange(n) % 3 == 0, 1.6, 1.1)
    grid = GridSpec((-8., -8., -8.), (33, 33, 33), 0.5)
    cfg = SolveConfig(tol=1e-12, max_iter=20000)
    pbm = PBModel(eps_in=1.0, electrolyte=LinearSalt(0.15), boundary="sdh")
    m = PolModel(True, False, "gaussian", groups)
    p = params(par, n)
    Q = jnp.zeros(2)
    fn = make_qeq_pb(m, pbm, grid, float(radii.max()), cfg, tol=1e-12)
    t0 = time.perf_counter()
    out = fn(jnp.asarray(coords), jnp.asarray(radii), p, Q)
    wall = time.perf_counter() - t0
    op = ResponseOperator(pbm, grid, float(radii.max()), coords, radii, cfg)
    krf, ok = op.dense(block=n)
    d = solve_dense(m, coords, p, Q)
    Kt = d["K"] + 0.5 * (np.asarray(krf) + np.asarray(krf).T)
    C = d["C"]
    A = np.block([[Kt, C.T], [C, np.zeros((2, 2))]])
    sol = np.linalg.solve(A, np.concatenate([-d["b"], np.zeros(2)]))
    q_ref = sol[:n]
    e_ref = 0.5 * q_ref @ Kt @ q_ref + d["b"] @ q_ref + float(functional(m, jnp.zeros(n), jnp.asarray(coords), p))
    o = {"status": STATUS_NAMES[int(out["status"])], "iters": int(out["iterations"]), "wall_first_s": wall,
         "q_vs_dense": float(np.abs(np.asarray(out["q"]) - q_ref).max()), "max_abs_q": float(np.abs(q_ref).max()),
         "q_vacuum_dense": d["z"].tolist(), "q_pb": np.asarray(out["q"]).tolist(),
         "energy_rel_vs_dense": abs(float(out["energy"]) - e_ref) / abs(e_ref), "energy_pb": float(out["energy_pb"]),
         "consistent_dielectric": bool(out["consistent_dielectric"]), "pb_grad_valid": bool(out["pb_grad_valid"])}
    dd = 1e-4
    errs = []
    for i, a in ((0, 0), (1, 2), (4, 1)):
        cp, cm = coords.copy(), coords.copy()
        cp[i, a] += dd
        cm[i, a] -= dd
        num = -(float(fn(jnp.asarray(cp), jnp.asarray(radii), p, Q)["energy"])
                - float(fn(jnp.asarray(cm), jnp.asarray(radii), p, Q)["energy"])) / (2 * dd)
        errs.append(abs(num - float(out["forces"][i, a])))
    o["force_vs_fd_max"] = float(max(errs))
    o["max_abs_force"] = float(np.abs(np.asarray(out["forces"])).max())
    return o


def part_g():
    coords, groups, par = cluster(333, seed=10, radius=15.0)  # 12 Å 时随机放置放不下（2026-12-05 空转 10 min）
    n = len(coords)
    o = {"n_sites": n}
    for tag, m in (("qeq", PolModel(True, False, "gaussian", groups)),
                   ("qeq_dipoles", PolModel(True, True, "gaussian", groups))):
        p = params(par, n)
        ef = make_energy_force(m, tol=1e-8, max_iter=2000)
        c = jnp.asarray(coords)
        Q = jnp.zeros(333)
        t0 = time.perf_counter()
        out = jax.block_until_ready(ef(c, p, Q))
        first = time.perf_counter() - t0
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            jax.block_until_ready(ef(c, p, Q))
            ts.append(time.perf_counter() - t0)
        o[tag] = {"status": STATUS_NAMES[int(out["status"])], "iters": int(out["iterations"]),
                  "relres": float(out["relative_residual"]), "first_s": first, "steady_s": ts}
    return o


PARTS = {"A_analytic": part_a, "B_dense_vs_cg": part_b, "C_stability": part_c, "D_reciprocity": part_d,
         "E_derivatives": part_e, "F_pb_coupling": part_f, "G_timing": part_g}
sel = sys.argv[1:] or list(PARTS)
if os.path.exists("probe_m11.json"):
    OUT = json.load(open("probe_m11.json"))
for k in sel:
    t0 = time.perf_counter()
    OUT[k] = PARTS[k]()
    OUT[k]["_wall_s"] = time.perf_counter() - t0
    log(k, json.dumps(OUT[k], indent=1))
    with open("probe_m11.json", "w") as f:
        json.dump(OUT, f, indent=1)
log("load", open("/proc/loadavg").read().strip())
