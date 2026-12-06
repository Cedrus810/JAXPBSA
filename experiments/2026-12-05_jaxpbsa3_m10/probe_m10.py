"""M10 实测（计划 docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-m10.md §5–§6）。181 CPU fp64。

输出 probe_m10.json。各段独立，单独计时。
"""
import json
import math
import sys
import time

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from jaxpbsa.constants import COULOMB_K
from jaxpbsa.particle import PME, Exclusions, cell_gradient, coulomb_open, ewald_reference

OUT = {}
M_NACL, M_CSCL, XI_SC = 1.747564594633182, 1.762674773070, 2.837297479480620


def log(*a):
    print(*a, flush=True)


def rel(a, b):
    return float(abs(a - b) / abs(b))


# ---------------- 体系 ----------------
def nacl_conv(a):
    na = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]]) * a
    return np.vstack([na, na + [a / 2, 0, 0]]), np.r_[np.ones(4), -np.ones(4)], np.eye(3) * a


def supercell(c, q, box, n):
    sh = np.array([[i, j, k] for i in range(n) for j in range(n) for k in range(n)]) @ box
    return (c[None] + sh[:, None]).reshape(-1, 3), np.tile(q, n ** 3), box * n


TRI = np.array([[13.0, 0, 0], [3.0, 12.5, 0], [-2.0, 4.0, 12.0]])  # OpenMM 约化形式


def random_system(n_mol=12, seed=0, box=TRI, charged=0.0):
    """n_mol 个双原子"分子"（键长 1.0–1.5 Å），分子内一对排除；分数坐标均匀。"""
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < 2 * n_mol:
        s = rng.uniform(0, 1, 3) @ box
        d = rng.normal(size=3)
        p2 = s + d / np.linalg.norm(d) * rng.uniform(1.0, 1.5)
        ok = all(np.linalg.norm(_mi(p - s, box)) > 2.2 and np.linalg.norm(_mi(p - p2, box)) > 2.2 for p in pts)
        if ok:
            pts += [s, p2]
    c = np.array(pts)
    q = rng.normal(0, 0.6, 2 * n_mol)
    q += (charged - q.sum()) / len(q)
    pairs = np.array([[2 * i, 2 * i + 1] for i in range(n_mol)])
    scale = np.where(np.arange(n_mol) % 2 == 0, 0.0, 1 / 1.2)
    return c, q, Exclusions.create(pairs, scale)


def _mi(d, box):
    s = d @ np.linalg.inv(box)
    return (s - np.round(s)) @ box


def ref(c, q, box, excl=None, alpha=0.3, n_images=3, k_max=10, **kw):
    return ewald_reference(c, q, box, alpha, n_images, k_max, excl, **kw)


# ---------------- A 解析晶格 ----------------
def part_a():
    a = 5.64
    r0 = a / 2
    e0 = -M_NACL * COULOMB_K / r0
    c, q, box = nacl_conv(a)
    o = {"nacl_conv": {str(al): rel(float(ref(c, q, box, alpha=al, n_images=3, k_max=8)["energy"]) / 4, e0)
                       for al in (0.5, 0.8, 1.1)}}
    prim = np.array([[0, .5, .5], [.5, 0, .5], [.5, .5, 0]]) * a
    o["nacl_prim_triclinic"] = rel(float(ref(np.array([[0, 0, 0], [r0, 0, 0]]), np.array([1., -1.]), prim,
                                            alpha=0.8, n_images=4, k_max=8)["energy"]), e0)
    acs = 4.11
    ecs = -M_CSCL * COULOMB_K / (acs * math.sqrt(3) / 2)
    o["cscl"] = rel(float(ref(np.array([[0, 0, 0], [acs / 2] * 3]), np.array([1., -1.]), np.eye(3) * acs,
                              alpha=0.8, n_images=4, k_max=8)["energy"]), ecs)
    for L in (10.0, 17.0):
        o[f"wigner_L{L}"] = rel(float(ref(np.zeros((1, 3)), np.ones(1), np.eye(3) * L, alpha=0.4, n_images=3,
                                          k_max=12)["energy"]), -XI_SC * COULOMB_K / (2 * L))
    # PME：NaCl 2×2×2 立方超胞；FCC 原胞 3×3×3 三斜超胞
    c2, q2, b2 = supercell(c, q, box, 2)
    o["pme_nacl_2x2x2"] = {}
    for mesh, p in ((16, 4), (16, 6), (24, 6), (32, 8)):
        e = PME((mesh,) * 3, alpha=0.7, cutoff=5.6, order=p).energy(c2, q2, b2)
        o["pme_nacl_2x2x2"][f"K{mesh}_p{p}"] = rel(float(e["energy"]) / 32, e0)
    cp, qp, bp = supercell(np.array([[0, 0, 0], [r0, 0, 0]]), np.array([1., -1.]), prim, 3)
    o["pme_fcc_prim_3x3x3"] = {}
    for mesh, p in ((24, 6), (32, 6), (32, 8)):
        e = PME((mesh,) * 3, alpha=0.75, cutoff=4.8, order=p).energy(cp, qp, bp)
        o["pme_fcc_prim_3x3x3"][f"K{mesh}_p{p}"] = rel(float(e["energy"]) / 27, e0)
        o["pme_fcc_prim_3x3x3"]["cutoff_ok"] = bool(e["cutoff_ok"])
        o["pme_fcc_prim_3x3x3"]["cutoff_jump_bound"] = float(e["cutoff_jump_bound"])
    return o


# ---------------- B α 无关 ----------------
def part_b():
    o = {}
    for tag, ch in (("neutral", 0.0), ("charged", 1.3)):
        c, q, ex = random_system(charged=ch)
        es = {str(al): float(ref(c, q, TRI, ex, alpha=al, n_images=3, k_max=12)["energy"]) for al in (0.25, 0.3, 0.35)}
        v = np.array(list(es.values()))
        o[tag] = {"energies": es, "max_rel_spread": float(np.ptp(v) / abs(v.mean()))}
    return o


# ---------------- C 对 OpenMM ----------------
def part_c():
    try:
        import openmm as mm
        from openmm import unit
    except Exception as e:  # noqa: BLE001
        return {"skipped": repr(e)}
    o = {}
    rect = np.diag(np.diag(TRI))
    cases = (("rect_ewald_neutral", 0.0, rect, "Ewald"), ("rect_ewald_charged", 1.3, rect, "Ewald"),
             ("tri_pme_neutral", 0.0, TRI, "PME"), ("tri_pme_charged", 1.3, TRI, "PME"))
    for tag, ch, bx, meth in cases:
        c, q, ex = random_system(charged=ch, box=bx)
        sysm = mm.System()
        for _ in q:
            sysm.addParticle(1.0)
        sysm.setDefaultPeriodicBoxVectors(*[mm.Vec3(*(row / 10)) for row in bx])
        nb = mm.NonbondedForce()
        nb.setNonbondedMethod(getattr(mm.NonbondedForce, meth))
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
        efn = lambda x: ref(x, q, bx, ex, alpha=0.3, n_images=3, k_max=12)["energy"]  # noqa: E731
        e_ref = float(efn(jnp.asarray(c)))
        f_ref = -np.asarray(jax.grad(efn)(jnp.asarray(c)))
        o[tag] = {"openmm_method": meth, "openmm_tol": 1e-8, "E_openmm": e_omm, "E_ref": e_ref, "rel_E": rel(e_ref, e_omm),
                  "max_abs_dF": float(np.abs(f_ref - f_omm).max()), "max_abs_F": float(np.abs(f_ref).max()),
                  "openmm_version": mm.__version__}
    return o


# ---------------- D PME 对 Ewald 参考 ----------------
def part_d():
    o = {}
    for tag, ch in (("neutral", 0.0), ("charged", 1.3)):
        c, q, ex = random_system(charged=ch)
        efn = lambda x: ref(x, q, TRI, ex, alpha=0.3, n_images=3, k_max=12)["energy"]  # noqa: E731
        e_r = float(efn(jnp.asarray(c)))
        f_r = -np.asarray(jax.grad(efn)(jnp.asarray(c)))
        rows = {}
        for mesh, p in ((16, 4), (16, 6), (24, 6), (32, 6), (32, 8), (48, 8)):
            pm = PME((mesh,) * 3, alpha=0.65, cutoff=5.5, order=p)
            pf = lambda x: pm.energy(x, q, TRI, ex)["energy"]  # noqa: E731
            e_p = float(pf(jnp.asarray(c)))
            f_p = -np.asarray(jax.grad(pf)(jnp.asarray(c)))
            rows[f"K{mesh}_p{p}"] = {"rel_E": rel(e_p, e_r), "max_abs_dF": float(np.abs(f_p - f_r).max())}
        e = PME((48,) * 3, alpha=0.65, cutoff=5.5, order=8).energy(c, q, TRI, ex)
        o[tag] = {"E_ref": e_r, "max_abs_F": float(np.abs(f_r).max()), "rows": rows,
                  "cutoff_ok": bool(e["cutoff_ok"]), "cutoff_jump_bound": float(e["cutoff_jump_bound"])}
    # 平移：PME 能量随整体平移的变化
    c, q, ex = random_system()
    pm = PME((32,) * 3, alpha=0.65, cutoff=5.5, order=6)
    es = [float(pm.energy(c + s, q, TRI, ex)["energy"])
          for s in np.random.default_rng(3).uniform(0, 1, (8, 3)) @ (TRI / 32)]
    o["pme_translation_K32_p6_rel_spread"] = float(np.ptp(es) / abs(np.mean(es)))
    return o


# ---------------- E 晶胞导数 ----------------
def part_e():
    c, q, ex = random_system()
    o = {}
    backends = {
        "ewald_ref": lambda x, b: ref(x, q, b, ex, alpha=0.3, n_images=3, k_max=12)["energy"],
        "pme_K32_p6": lambda x, b: PME((32,) * 3, alpha=0.65, cutoff=5.5, order=6).energy(x, q, b, ex)["energy"],
    }
    s = c @ np.linalg.inv(TRI)
    for name, fn in backends.items():
        g = cell_gradient(fn, c, TRI)
        num = np.zeros((3, 3))
        d = 1e-4
        for a_ in range(3):
            for b_ in range(3):
                if TRI[a_, b_] == 0 and b_ > a_:
                    continue
                bp, bm = TRI.copy(), TRI.copy()
                bp[a_, b_] += d
                bm[a_, b_] -= d
                num[a_, b_] = (float(fn(jnp.asarray(s @ bp), jnp.asarray(bp)))
                               - float(fn(jnp.asarray(s @ bm), jnp.asarray(bm)))) / (2 * d)
        gf = np.asarray(g["dE_dbox_frac"])
        msk = ~((TRI == 0) & (np.arange(3)[None, :] > np.arange(3)[:, None]))
        e0 = float(fn(jnp.asarray(c), jnp.asarray(TRI)))
        o[name] = {"max_abs_fd_err": float(np.abs(gf - num)[msk].max()), "max_abs_grad": float(np.abs(gf).max()),
                   "euler_trace_plus_E_rel": float(abs(np.trace(np.asarray(g["strain_derivative"])) + e0) / abs(e0))}
    # NaCl 解析：E(a) = −4 M k / (a/2)，dE/da = −E/a
    a = 5.64
    c2, q2, b2 = supercell(*nacl_conv(a), 2)
    fn = lambda x, b: PME((24,) * 3, alpha=0.7, cutoff=5.6, order=6).energy(x, q2, b)["energy"]  # noqa: E731
    g = cell_gradient(fn, c2, b2)
    e0 = float(fn(jnp.asarray(c2), jnp.asarray(b2)))
    o["nacl_pme_dE_dL_vs_analytic_rel"] = rel(float(np.trace(np.asarray(g["dE_dbox_frac"]))), -e0 / (2 * a))
    return o


# ---------------- F 溢出 ----------------
def part_f():
    c, q, ex = random_system()
    full = PME((24,) * 3, alpha=0.65, cutoff=5.5, order=6).energy(c, q, TRI, ex)
    small = PME((24,) * 3, alpha=0.65, cutoff=5.5, order=6, capacity=20).energy(c, q, TRI, ex)
    return {"n_pairs": int(full["n_pairs"]), "overflow_full": bool(full["overflow"]),
            "overflow_cap20": bool(small["overflow"]), "E_full": float(full["energy"]), "E_cap20": float(small["energy"])}


# ---------------- G 大盒极限 ----------------
def part_g():
    rng = np.random.default_rng(7)
    c = rng.normal(0, 1.5, (6, 3))
    q = rng.normal(0, 0.6, 6)
    q -= q.mean()
    ex = Exclusions.create([[0, 1], [2, 3]], [0.0, 0.5])
    e_open = float(coulomb_open(c, q, ex))
    o = {"E_open": e_open}
    for L in (20.0, 40.0, 80.0):
        al = 6.0 / L
        e = ref(c, q, np.eye(3) * L, ex, alpha=al, n_images=2, k_max=10, surface_eps=1.0)
        e_tf = ref(c, q, np.eye(3) * L, ex, alpha=al, n_images=2, k_max=10)
        o[f"L{L}"] = {"vacuum_minus_open": float(e["energy"]) - e_open,
                      "tinfoil_minus_open": float(e_tf["energy"]) - e_open}
    # 开放边界直接和对手算
    d = c[:, None] - c[None]
    r = np.linalg.norm(d, axis=-1) + np.eye(6)
    hand = 0.5 * np.sum((q[:, None] * q[None] / r) * (1 - np.eye(6))) - (q[0] * q[1] / r[0, 1] + 0.5 * q[2] * q[3] / r[2, 3])
    o["open_vs_hand_rel"] = rel(e_open, COULOMB_K * hand)
    return o


# ---------------- I 计时 ----------------
def part_i():
    rng = np.random.default_rng(11)
    n, L = 3000, 40.0
    c = rng.uniform(0, L, (n, 3))
    q = rng.normal(0, 0.5, n)
    q -= q.mean()
    box = np.eye(3) * L
    pm = PME((48,) * 3, alpha=0.35, cutoff=9.0, order=6, capacity=400_000)
    nl = jax.jit(lambda x: pm.neighbor_pairs(x, jnp.asarray(box), skin=1.0))
    vg = jax.jit(jax.value_and_grad(lambda x, nlist: pm.energy(x, q, box, None, nlist)["energy"]))
    o = {"n_atoms": n, "box_A": L, "mesh": 48, "order": 6, "cutoff": 9.0, "alpha": 0.35}
    t0 = time.perf_counter()
    lst = jax.block_until_ready(nl(jnp.asarray(c)))
    o["nlist_first_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    lst = jax.block_until_ready(nl(jnp.asarray(c)))
    o["nlist_s"] = time.perf_counter() - t0
    o["n_pairs"], o["overflow"] = int(lst[1]), bool(lst[2])
    t0 = time.perf_counter()
    jax.block_until_ready(vg(jnp.asarray(c), lst))
    o["energy_force_first_s"] = time.perf_counter() - t0
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        jax.block_until_ready(vg(jnp.asarray(c), lst))
        ts.append(time.perf_counter() - t0)
    o["energy_force_s"] = ts
    return o


PARTS = {"A_lattice": part_a, "B_alpha": part_b, "C_openmm": part_c, "D_pme_vs_ref": part_d,
         "E_cell": part_e, "F_overflow": part_f, "G_open_limit": part_g, "I_timing": part_i}
sel = sys.argv[1:] or list(PARTS)
for k in sel:
    t0 = time.perf_counter()
    OUT[k] = PARTS[k]()
    OUT[k]["_wall_s"] = time.perf_counter() - t0
    log(k, json.dumps(OUT[k], indent=1))
    with open("probe_m10.json", "w") as f:
        json.dump(OUT, f, indent=1)
log("load", open("/proc/loadavg").read().strip())
