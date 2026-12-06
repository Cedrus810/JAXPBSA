"""3.0 整体收口实测（计划 docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-consolidation.md）。181 CPU。输出 probe.json。"""
import json
import os
import sys
import time

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from jaxpbsa.autodiff import make_hvp
from jaxpbsa.engine import Engine, Grid, ParticleEngine, PolarizationEngine, System, pb_model
from jaxpbsa.engine.result import STATUS_NAMES
from jaxpbsa.pb.single_state import SolveConfig

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = json.load(open("probe.json")) if os.path.exists("probe.json") else {}
MODEL = pb_model(1.0, 78.54, salt_molar=0.15, boundary="sdh")
DIP = System.create(np.array([[-0.2, 0.013, 0.007], [0.2, -0.011, 0.005]]), [1.0, -0.6], [0.18, 0.16])
GDIP = Grid((-0.8, -0.8, -0.8), (33, 33, 33), 0.05)


def log(*a):
    print(*a, flush=True)


def s4_ligand():
    from jaxpbsa.openmm_io import load_canonical
    d = load_canonical(root=ROOT)
    pos_a, q, rad_a = (np.asarray(d[k]) for k in ("positions_A", "charge", "radii"))
    lig = np.asarray(d["ligand_idx"])
    c = pos_a[lig]
    center = 0.5 * (c.min(0) + c.max(0))
    return System.from_angstrom(c, q[lig], rad_a[lig]), Grid(tuple(float(x - 24.0) / 10 for x in center), (97, 97, 97), 0.05)


def cast(s, dt):
    return System.create(jnp.asarray(s.positions, dt), jnp.asarray(s.charges, dt), jnp.asarray(s.radii, dt))


def part_precision():
    o = {}
    for name, (sysm, grid) in (("dipole_33", (DIP, GDIP)), ("s4_ligand_97", s4_ligand())):
        rmax = float(np.max(np.asarray(sysm.radii)))
        ref = Engine(MODEL, grid, rmax, SolveConfig(tol=1e-10, max_iter=20000)).energy_and_forces(sysm)
        e64, f64 = float(ref["energy"]), np.asarray(ref["forces"])
        rows = {"E64_kJ_mol": e64, "max_abs_F64": float(np.abs(f64).max())}
        for tol in (1e-4, 1e-5, 1e-6):
            eng = Engine(MODEL, grid, rmax, SolveConfig(tol=tol, max_iter=20000), dtype=jnp.float32)
            fn = jax.jit(eng.energy_and_forces)
            s32 = cast(sysm, jnp.float32)
            t0 = time.perf_counter()
            r = jax.block_until_ready(fn(s32))
            first = time.perf_counter() - t0
            t0 = time.perf_counter()
            r = jax.block_until_ready(fn(s32))
            steady = time.perf_counter() - t0
            f32 = np.asarray(r["forces"], float)
            rows[f"fp32_tol{tol:g}"] = {
                "energy_dtype": str(r["energy"].dtype), "forces_dtype": str(r["forces"].dtype),
                "status": [STATUS_NAMES[int(s)] for s in r["status"]], "grad_valid": bool(r["grad_valid"]),
                "relres": [float(x) for x in r["relative_residual"]],
                "rel_E": abs(float(r["energy"]) - e64) / abs(e64),
                "max_abs_dF": float(np.abs(f32 - f64).max()),
                "rel_dF_over_maxF": float(np.abs(f32 - f64).max() / np.abs(f64).max()),
                "first_s": first, "steady_s": steady}
        t0 = time.perf_counter()
        eng64 = Engine(MODEL, grid, rmax, SolveConfig(tol=1e-6, max_iter=20000))
        fn = jax.jit(eng64.energy_and_forces)
        jax.block_until_ready(fn(sysm))
        t0 = time.perf_counter()
        jax.block_until_ready(fn(sysm))
        rows["fp64_tol1e-06_steady_s"] = time.perf_counter() - t0
        o[name] = rows
        log(name, json.dumps(rows))
    return o


def part_tangent():
    eng = Engine(MODEL, GDIP, 0.18, SolveConfig(tol=1e-10, max_iter=20000))
    c, q, r = eng._internal(DIP)
    t = jnp.asarray(np.random.default_rng(0).normal(size=(2, 3)))
    o = {}
    for ttol in (1e-10, 1e-6, 1e-3):
        fn = make_hvp(MODEL, GDIP.spec(), 1.8, SolveConfig(tol=1e-10, max_iter=20000), "coulomb", ttol, diagnostics=True)
        hc, _, _, d = fn(c, q, r, t, jnp.zeros(2), jnp.zeros(2))
        o[f"tangent_tol_{ttol:g}"] = {k: (float(v) if v.dtype != bool else bool(v)) for k, v in d.items()}
        o[f"tangent_tol_{ttol:g}"]["max_abs_hvp"] = float(jnp.abs(hc).max())
    ref = np.asarray(make_hvp(MODEL, GDIP.spec(), 1.8, SolveConfig(tol=1e-10, max_iter=20000), "coulomb", 1e-12)
                     (c, q, r, t, jnp.zeros(2), jnp.zeros(2))[0])
    for ttol in (1e-6, 1e-3):
        fn = make_hvp(MODEL, GDIP.spec(), 1.8, SolveConfig(tol=1e-10, max_iter=20000), "coulomb", ttol)
        o[f"tangent_tol_{ttol:g}"]["hvp_err_vs_1e-12"] = float(np.abs(np.asarray(fn(c, q, r, t, jnp.zeros(2), jnp.zeros(2))[0]) - ref).max())
    rep = eng.hvp_report(DIP, np.asarray(t) / 10)
    o["engine_hvp_report"] = {k: (float(v) if k != "hvp" and v.dtype != bool else (bool(v) if k != "hvp" else None))
                              for k, v in rep.items() if k != "hvp"}
    return o


def part_failure():
    o = {}
    eng = Engine(MODEL, GDIP, 0.18, SolveConfig(tol=1e-10, max_iter=3))
    r = eng.energy_and_forces(DIP)
    o["max_iter3"] = {"status": [STATUS_NAMES[int(s)] for s in r["status"]], "grad_valid": bool(r["grad_valid"])}
    eng = Engine(MODEL, GDIP, 0.18, SolveConfig(tol=1e-10, max_iter=20000))
    bad = DIP.replace(positions=DIP.positions.at[0, 0].set(jnp.nan))
    r = eng.energy_and_forces(bad)
    o["nan_position"] = {"status": [STATUS_NAMES[int(s)] for s in r["status"]], "grad_valid": bool(r["grad_valid"]),
                         "energy": float(r["energy"])}
    rep = eng.hvp_report(bad, np.ones((2, 3)) * 0.01)
    o["nan_position_hvp"] = {"forward_valid": bool(rep["forward_valid"]),
                             "tangent_relres_solvent": float(rep["tangent_relres_solvent"])}
    # 批量：4 个构象，其中第 3 个是 NaN
    rng = np.random.default_rng(1)
    pos = np.stack([np.asarray(DIP.positions) + rng.normal(0, 0.01, (2, 3)) for _ in range(4)])
    pos[2, 0, 0] = np.nan
    sb = System.create(pos, np.tile([1.0, -0.6], (4, 1)), np.tile([0.18, 0.16], (4, 1)))
    t0 = time.perf_counter()
    rb = eng.energy_and_forces_batch(sb)
    wall = time.perf_counter() - t0
    singles = [eng.energy_and_forces(System.create(pos[i], [1.0, -0.6], [0.18, 0.16])) for i in range(4)]
    good = [0, 1, 3]
    o["batch"] = {"grad_valid": [bool(x) for x in rb["grad_valid"]],
                  "status_solvent": [STATUS_NAMES[int(x)] for x in rb["status"][0]],
                  "max_abs_dE_vs_single": float(max(abs(float(rb["energy"][i]) - float(singles[i]["energy"])) for i in good)),
                  "max_abs_dF_vs_single": float(max(np.abs(np.asarray(rb["forces"][i]) - np.asarray(singles[i]["forces"])).max() for i in good)),
                  "wall_first_s": wall}
    return o


def part_wrappers():
    from jaxpbsa.constants import NM_TO_ANGSTROM as A
    from jaxpbsa.particle import PME
    from jaxpbsa.polarization import PolModel, PolParams, make_energy_force
    o = {}
    rng = np.random.default_rng(3)
    box = np.array([[13.0, 0, 0], [3.0, 12.5, 0], [-2.0, 4.0, 12.0]])
    c = rng.uniform(0, 1, (16, 3)) @ box
    q = rng.normal(0, 0.5, 16)
    q -= q.mean()
    pme = PME((32,) * 3, 0.65, 5.5, 6)
    ri = pme.energy(c, q, box)
    gi = -np.asarray(jax.grad(lambda x: pme.energy(x, q, box)["energy"])(jnp.asarray(c)))
    pe = ParticleEngine("pme", mesh=(32,) * 3, alpha_per_nm=6.5, cutoff_nm=0.55, order=6)
    sysm = System.create(c / A, q, np.zeros(16))
    rp = pe.energy_and_forces(sysm, box / A)
    o["particle_pme"] = {"rel_E": abs(float(rp["energy"]) / 4.184 - float(ri["energy"])) / abs(float(ri["energy"])),
                         "max_rel_F": float(np.abs(np.asarray(rp["forces"]) / 41.84 - gi).max() / np.abs(gi).max())}
    # padding：追加 2 个 padding 槽位，坐标与第一个原子重合
    cpad = np.vstack([c, c[:1], c[:1]]) / A
    sp = System.create(cpad, np.r_[q, 0.3, -0.2], np.zeros(18), np.r_[np.ones(16, bool), False, False])
    rpad = pe.energy_and_forces(sp, box / A)
    o["particle_padding_dE"] = abs(float(rpad["energy"]) - float(rp["energy"]))
    o["particle_padding_forces_finite"] = bool(np.all(np.isfinite(np.asarray(rpad["forces"]))))
    # 极化
    sys.path.insert(0, os.path.join(ROOT, "experiments", "2026-12-05_jaxpbsa3_m11"))
    from common import cluster
    cc, groups, par = cluster(3, seed=5)
    n = len(cc)
    m = PolModel(True, True, "gaussian", groups)
    e_int = rng.normal(0, 0.01, (n, 3))
    pi = PolParams.create(n, chi=par["chi"], eta=par["eta"], sigma=par["sigma"], alpha=par["alpha"], e_ext=e_int)
    oi = make_energy_force(m, 1e-12)(jnp.asarray(cc), pi, jnp.zeros(3))
    from jaxpbsa.constants import COULOMB_K
    pp = PolarizationEngine.params(n, chi=par["chi"] * 4.184, eta=par["eta"] * 4.184, sigma_nm=par["sigma"] / A,
                                   alpha_nm3=par["alpha"] / A ** 3, e_ext=e_int * 4.184 * A * COULOMB_K)
    op = PolarizationEngine(m, 1e-12).energy_and_forces(cc / A, pp)
    o["polarization"] = {"rel_E": abs(float(op["energy"]) / 4.184 - float(oi["energy"])) / abs(float(oi["energy"])),
                         "max_dq": float(np.abs(np.asarray(op["q"]) - np.asarray(oi["q"])).max()),
                         "max_rel_mu": float(np.abs(np.asarray(op["mu"]) * A - np.asarray(oi["mu"])).max() / np.abs(np.asarray(oi["mu"])).max()),
                         "max_rel_F": float(np.abs(np.asarray(op["forces"]) / 41.84 - np.asarray(oi["forces"])).max() / np.abs(np.asarray(oi["forces"])).max())}
    return o


def part_eggbox():
    o = {}
    ion = lambda off: System.create(np.array([[off, off, off]]), [1.0], [0.2])  # noqa: E731
    for n, h in ((33, 0.05), (65, 0.025), (129, 0.0125)):
        g = Grid((-0.8, -0.8, -0.8), (n, n, n), h)
        eng = Engine(MODEL, g, 0.2, SolveConfig(tol=1e-10, max_iter=20000))
        fn = jax.jit(eng.energy_and_forces)
        es, fs = [], []
        t0 = time.perf_counter()
        for k in range(8):
            r = fn(ion(h * k / 8))
            es.append(float(r["energy"]))
            fs.append(np.asarray(r["forces"])[0])
        es = np.array(es)
        o[f"h{h}"] = {"E_mean": float(es.mean()), "E_spread": float(np.ptp(es)), "E_rel_spread": float(np.ptp(es) / abs(es.mean())),
                      "max_abs_F": float(np.abs(fs).max()), "wall_s": time.perf_counter() - t0}
        log(n, o[f"h{h}"])
    return o


def part_single_ion():
    eng = Engine(MODEL, GDIP, 0.2, SolveConfig(tol=1e-10, max_iter=20000))
    pos = np.array([[0.01, 0.02, 0.0]])
    f = np.asarray(eng.energy_and_forces(System.create(pos, [1.0], [0.2]))["forces"])
    o = {"forces": f.tolist()}
    for d in (1e-4, 1e-5, 1e-6):
        errs = []
        for a in range(3):
            pp, pm = pos.copy(), pos.copy()
            pp[0, a] += d
            pm[0, a] -= d
            num = -(float(eng.energy(System.create(pp, [1.0], [0.2]))) - float(eng.energy(System.create(pm, [1.0], [0.2])))) / (2 * d)
            errs.append(abs(num - f[0, a]) / max(1.0, abs(f[0, a])))
        o[f"fd_rel_err_d{d:g}"] = max(errs)
    return o


PARTS = {"single_ion_fd": part_single_ion, "precision": part_precision, "tangent": part_tangent, "failure": part_failure,
         "wrappers": part_wrappers, "eggbox": part_eggbox}
for k in sys.argv[1:] or list(PARTS):
    t0 = time.perf_counter()
    OUT[k] = PARTS[k]()
    OUT[k]["_wall_s"] = time.perf_counter() - t0
    log(k, json.dumps(OUT[k], indent=1))
    json.dump(OUT, open("probe.json", "w"), indent=1)
log("load", open("/proc/loadavg").read().strip())
