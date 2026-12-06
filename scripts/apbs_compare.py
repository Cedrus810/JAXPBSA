#!/usr/bin/env python
"""JAXPBSA 2.0 与 APBS 3.4.1 对拍 (计划 Task 13/14)。

用法:
  python scripts/apbs_compare.py ion|dipole|s4lig [--mode fixed|self]
    fixed: JAX 读入 APBS 写出的 charge/dielx/diely/dielz, 用同一离散场、bcfl zero 求解,
           只比较 stencil、边界与迭代 (设计稿 §APBS 兼容范围 第一段 "先固定离散图")
    self:  JAX 用自己的 binary SES 从同一 PQR 构图 (Task 14)

输出: experiments/2026-12-01_jaxpbsa2_apbs_compare/<case>_<mode>/
能量比较一律用 kT: APBS kJ/mol ÷ (Vunit_kb·T·Vunit_Na/1000) = ÷ 2.478957 (generic/vunit.h)。
"""
import json
import os
import re
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APBS = "/home/ruigengji/software/APBS-3.4.1.Linux/bin/apbs"
OUT = os.environ.get("APBS_COMPARE_OUT", os.path.join(ROOT, "experiments", "2026-12-01_jaxpbsa2_apbs_compare"))  # 2026-12-06：论文 S4-1 输出另放
APBS_KT_KJ = 1.3806581e-23 * 298.15 * 6.0221367e23 / 1000.0

TEMPLATE = """read
    mol pqr mol.pqr
end
elec name solv
    mg-manual
    dime {n} {n} {n}
    grid {h} {h} {h}
    gcent {cx:.6f} {cy:.6f} {cz:.6f}
    mol 1
    lpbe
    bcfl zero
    pdie 1.0
    sdie 78.54
    chgm spl0
    srfm mol
    srad 1.4
    sdens 10.0
    swin 0.3
    temp 298.15
    calcenergy total
    calcforce no
    write pot dx pot
    write charge dx charge
    write dielx dx dielx
    write diely dx diely
    write dielz dx dielz
end
quit
"""


def compare_fields(u_jax, u_ref, interface_mask) -> dict:
    d = np.asarray(u_jax, float) - np.asarray(u_ref, float)
    m = np.asarray(interface_mask, bool)
    peak = float(np.max(np.abs(u_ref))) or 1.0
    return {"rms": float(np.sqrt(np.mean(d * d))), "max_abs": float(np.max(np.abs(d))),
            "max_rel_to_peak": float(np.max(np.abs(d)) / peak),
            "rms_interface": float(np.sqrt(np.mean(d[m] ** 2))) if m.any() else 0.0,
            "max_abs_interface": float(np.max(np.abs(d[m]))) if m.any() else 0.0}


def parse_apbs_log(text: str) -> dict:
    out = {}
    matches = re.findall(r"Total electrostatic energy\s*=\s*([-+0-9.Ee]+)\s*kJ/mol", text)
    if matches:
        out["energy_kJ"] = float(matches[-1])
    m = re.search(r"zkappa2\s*=\s*([-+0-9.Ee]+)", text)
    if m:
        out["zkappa2"] = float(m.group(1))
    m = re.search(r"zmagic\s*=\s*([-+0-9.Ee]+)", text)
    if m:
        out["zmagic"] = float(m.group(1))
    return out


def case_atoms(case):
    if case == "ion":
        return np.array([[0.13, 0.07, 0.21]]), np.array([1.0]), np.array([2.0]), 65, 0.5
    if case == "dipole":
        c = np.array([[-1.2, 0.07, 0.21], [1.2, 0.07, 0.21]])
        return c, np.array([0.5, -0.5]), np.array([1.6, 1.6]), 65, 0.5
    if case == "quad":  # Task 3.5: 净电荷 0、偶极 0、四极非零
        c = np.array([[1.3, 0.07, 0.21], [-1.3, 0.07, 0.21], [0.0, 1.37, 0.21], [0.0, -1.23, 0.21]])
        return c, np.array([0.5, 0.5, -0.5, -0.5]), np.full(4, 1.5), 65, 0.5
    if case == "s4lig":
        sys.path.insert(0, ROOT)
        from jaxpbsa.openmm_io import load_canonical
        d = load_canonical(root=ROOT)
        li = np.asarray(d["ligand_idx"])
        return (np.asarray(d["positions_A"])[li], np.asarray(d["charge"])[li],
                np.asarray(d["radii"])[li], 97, 0.5)
    if case == "s4complex":  # 2026-12-06 论文 S4-1：复合物全部 1835 原子，网格同 make_grid(h 0.5, padding 20) = 161×161×193
        sys.path.insert(0, ROOT)
        from jaxpbsa.openmm_io import load_canonical
        from jaxpbsa.pb.grid import make_grid
        d = load_canonical(root=ROOT)
        pos = np.asarray(d["positions_A"])
        g = make_grid(pos[None], 0.5, padding=20.0)
        return pos, np.asarray(d["charge"]), np.asarray(d["radii"]), tuple(int(x) for x in g.shape), 0.5
    raise SystemExit(f"未知算例 {case}")


def face_mismatch_report(ours, apbs, coords, radii, grid, srad, sdens, irad=0.0) -> dict:
    """逐面比较 (APBS 布局, 含最外层)。对每个不同的面给出两个"到阈值的距离":
    到最近原子膨胀球面 (|f−x_i| − (r_i+srad)) 与到最近可及 SAS 点 (d − srad)。
    两者之一 |·| < 1e-9 Å 记为"取等边界", 否则是真实差异。"""
    from scipy.spatial import cKDTree
    from jaxpbsa.apbs.surface_mol import ref_sphere, ref_sphere_npts, sas_points
    c = np.asarray(coords, float); r = np.asarray(radii, float)
    sas = sas_points(c, r, srad, ref_sphere(ref_sphere_npts(r, srad, irad, sdens)))
    tree = cKDTree(sas)
    out = {"n_faces": 0, "n_mismatch": 0, "n_tie": 0, "examples": []}
    for axis, (mine, ref) in enumerate(zip(ours, apbs)):
        out["n_faces"] += int(ref.size)
        bad = np.argwhere(mine != ref)
        out["n_mismatch"] += int(len(bad))
        if not len(bad):
            continue
        ax = [grid.origin[d] + np.arange(grid.shape[d]) * grid.h for d in range(3)]
        ax[axis] = ax[axis] + 0.5 * grid.h
        pts = np.stack([ax[d][bad[:, d]] for d in range(3)], axis=1)
        d_atom = (np.linalg.norm(pts[:, None, :] - c[None], axis=-1) - (r + srad)[None]).min(axis=1)
        d_sas = tree.query(pts, k=1)[0] - srad
        tie = (np.abs(d_atom) < 1e-9) | (np.abs(d_sas) < 1e-9)
        out["n_tie"] += int(tie.sum())
        for k in range(min(5, len(bad))):
            out["examples"].append({"axis": "xyz"[axis], "ijk": bad[k].tolist(),
                                    "ours": float(mine[tuple(bad[k])]), "apbs": float(ref[tuple(bad[k])]),
                                    "d_atom_minus_thr": float(d_atom[k]), "d_sas_minus_srad": float(d_sas[k])})
    return out


def interface_nodes(ex, ey, ez):
    """与任一相邻面介电不同的节点 = 介电界面附近节点。"""
    n = (ex.shape[0] + 1, ex.shape[1], ex.shape[2])
    m = np.zeros(n, bool)
    jx = ex[1:] != ex[:-1]; m[1:-1] |= jx
    jy = ey[:, 1:] != ey[:, :-1]; m[:, 1:-1] |= jy
    jz = ez[:, :, 1:] != ez[:, :, :-1]; m[:, :, 1:-1] |= jz
    return m


FORCE_TEMPLATE = """read
    mol pqr mol.pqr
end
elec name solv
    mg-manual
    dime {n} {n} {n}
    grid {h} {h} {h}
    gcent {cx:.6f} {cy:.6f} {cz:.6f}
    mol 1
    lpbe
{ions}    bcfl zero
    pdie 1.0
    sdie 78.54
    chgm {chgm}
    srfm {srfm}
    srad 1.4
    sdens 10.0
    swin 0.3
    temp 298.15
    calcenergy total
    calcforce comps
    write pot dx pot
end
elec name ref
    mg-manual
    dime {n} {n} {n}
    grid {h} {h} {h}
    gcent {cx:.6f} {cy:.6f} {cz:.6f}
    mol 1
    lpbe
    bcfl zero
    pdie 1.0
    sdie 1.0
    chgm {chgm}
    srfm {srfm}
    srad 1.4
    sdens 10.0
    swin 0.3
    temp 298.15
    calcenergy total
    calcforce comps
end
print elecForce solv - ref end
print elecEnergy solv - ref end
quit
"""


def parse_print_forces(text: str, natoms: int) -> dict:
    """printElecForce (routines.c:3675) 的逐原子 12 位输出: '  qf  n  x y z' 等, kJ/mol/A。
    只取 'Printing per-atom forces' 之后的块 (PRINT 结果), 不取各 ELEC 的 mgF 日志行。"""
    i = text.rfind("Printing per-atom forces (kJ/mol/A)")
    if i < 0:
        raise SystemExit("APBS 日志里没有 PRINT elecForce 的逐原子输出")
    out = {k: np.full((natoms, 3), np.nan) for k in ("qf", "ib", "db", "tot")}
    for m in re.finditer(r"^\s+(qf|ib|db|tot)\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$", text[i:], re.M):
        out[m.group(1)][int(m.group(2))] = [float(m.group(3)), float(m.group(4)), float(m.group(5))]
    return out


def force_compare(case, srfm, chgm, salt):
    """Phase 4.4 calcforce (计划 2026-12-03-jaxpbsa-2-0-calcforce.md Task C2): APBS 溶剂化力
    (solv − ref) 的逐原子 qf/db/ib 与 JAX 坐标力分量 (APBS 常数) 对拍, 单位 kT/Å。"""
    import jax.numpy as jnp
    import jaxpbsa  # noqa: F401
    from jaxpbsa.constants import KT_TO_KCAL
    from jaxpbsa.formats.dx import read_dx
    from jaxpbsa.formats.pqr import write_pqr
    from jaxpbsa.apbs.maps import grid_from_dx
    from jaxpbsa.pb import PBParams, make_force_solver
    jaxpbsa.set_precision(64)
    coords, q, radii, n, h = case_atoms(case)
    wd = os.path.join(OUT, f"{case}_force_{srfm}_{chgm}" + (f"_salt{salt:g}" if salt > 0 else ""))
    os.makedirs(wd, exist_ok=True)
    write_pqr(os.path.join(wd, "mol.pqr"), coords, q, radii)
    center = 0.5 * (coords.min(0) + coords.max(0))
    ions = (f"    ion charge 1 conc {salt} radius 2.0\n    ion charge -1 conc {salt} radius 2.0\n"
            if salt > 0 else "")
    with open(os.path.join(wd, "apbs.in"), "w") as f:
        f.write(FORCE_TEMPLATE.format(n=n, h=h, cx=center[0], cy=center[1], cz=center[2],
                                      chgm=chgm, srfm=srfm, ions=ions))
    p = subprocess.run([APBS, "apbs.in"], cwd=wd, capture_output=True, text=True)
    with open(os.path.join(wd, "apbs.log"), "w") as f:
        f.write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    if p.returncode != 0:
        raise SystemExit(f"APBS 退出码 {p.returncode}, 见 {wd}/apbs.log")
    fa = parse_print_forces(p.stdout, len(q))
    grid = grid_from_dx(read_dx(os.path.join(wd, "pot.dx")))
    params = PBParams(surface="gaussian", gauss_selfcorr=False, ionic_strength_M=salt,
                      ion_radius=2.0, eps_in=1.0, eps_out=78.54, swin=0.0, tol=1e-10,
                      max_iter=50000, precond="jacobi", ref_solver="pcg")
    fn = make_force_solver(grid, radii, params, chgm=chgm, boundary="zero",
                           reference_boundary="zero", srfm=srfm, swin=0.3, components=True,
                           constants="apbs")
    out = fn(jnp.asarray(coords), jnp.asarray(q), jnp.asarray(radii))
    rep = {"case": case, "srfm": srfm, "chgm": chgm, "salt": salt, "grid": {
        "shape": grid.shape, "h": grid.h, "origin": grid.origin},
        "jax_converged": bool(out["converged"]),
        "units": "kT/A (APBS kJ/mol/A / APBS_KT_KJ; JAX kcal/mol/A / KT_TO_KCAL)", "components": {}}
    for k, jk in (("qf", "qf"), ("db", "db"), ("ib", "ib"), ("tot", "force_kcal_mol_A")):
        a = fa[k] / APBS_KT_KJ
        j = np.asarray(out[jk]) / KT_TO_KCAL
        d = j - a
        peak = float(np.max(np.abs(a)))
        rep["components"][k] = {
            "apbs_peak": peak, "max_abs_diff": float(np.max(np.abs(d))),
            "max_rel_to_peak": float(np.max(np.abs(d)) / peak) if peak > 0 else None,
            "net_apbs": a.sum(0).tolist(), "net_jax": j.sum(0).tolist()}
    rep["jax_bc_max_abs"] = float(np.max(np.abs(np.asarray(out["bc"])))) / KT_TO_KCAL
    with open(os.path.join(wd, "report.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


def npbe_compare(case, srfm, ions, qscale):
    """Phase 4.4 npbe (计划 2026-12-04-jaxpbsa-2-0-npbe.md D2): APBS 3.4.1 npbe 与 run_input
    (APBS 常数) 的势场、非线性残差与能量分量对拍。ions: [(价数, 浓度 M, 半径 Å), ...]。"""
    import jax.numpy as jnp
    import jaxpbsa  # noqa: F401
    import jaxpbsa.apbs.run as run_mod
    from jaxpbsa.apbs.input import parse_apbs_input
    from jaxpbsa.apbs.maps import grid_from_dx
    from jaxpbsa.formats.dx import read_dx
    from jaxpbsa.formats.pqr import read_pqr, write_pqr
    from jaxpbsa.pb.nonlinear_ions import ion_f, ion_terms
    from jaxpbsa.pb.operator import apply_operator, interior_mask
    coords, q, radii, n, h = case_atoms(case)
    q = q * qscale
    tag = "_".join(f"{z:+g}x{c:g}" for z, c, _ in ions) if ions else "nosalt"
    wd = os.path.join(OUT, f"{case}_npbe_{srfm}_{tag}" + (f"_q{qscale:g}" if qscale != 1 else ""))
    os.makedirs(wd, exist_ok=True)
    write_pqr(os.path.join(wd, "mol.pqr"), coords, q, radii)
    center = 0.5 * (coords.min(0) + coords.max(0))
    tpl = TEMPLATE.replace("    lpbe\n", "    npbe\n" + "".join(
        f"    ion charge {z:g} conc {c:g} radius {r:g}\n" for z, c, r in ions))
    tpl = tpl.replace("srfm mol", f"srfm {srfm}")
    for wline in ("charge", "dielx", "diely", "dielz"):
        tpl = tpl.replace(f"    write {wline} dx {wline}\n", "")
    with open(os.path.join(wd, "apbs.in"), "w") as f:
        f.write(tpl.format(n=n, h=h, cx=center[0], cy=center[1], cz=center[2]))
    p = subprocess.run([APBS, "apbs.in"], cwd=wd, capture_output=True, text=True)
    with open(os.path.join(wd, "apbs.log"), "w") as f:
        f.write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    if p.returncode != 0:
        raise SystemExit(f"APBS 退出码 {p.returncode}, 见 {wd}/apbs.log")
    io_mc = open(os.path.join(wd, "io.mc")).read() if os.path.exists(os.path.join(wd, "io.mc")) else ""
    text = p.stdout + io_mc
    log = parse_apbs_log(text)
    comp_a = {}
    for k in ("qmEnergy", "qfEnergy", "dielEnergy"):
        m = re.findall(rf"Vpmg_energy:\s+{k}\s*=\s*([-+0-9.Ee]+)\s*kT", text)
        if m:
            comp_a[k] = float(m[-1])
    pot = read_dx(os.path.join(wd, "pot.dx"))
    grid = grid_from_dx(pot)
    jdir = os.path.join(wd, "jax")
    os.makedirs(jdir, exist_ok=True)
    res = run_mod.run_input(os.path.join(wd, "apbs.in"), out_dir=jdir, precision=64, tol=1e-10,
                            max_iter=50000, constants="apbs")[0]
    u_j = read_dx(os.path.join(jdir, "pot.dx")).data
    with open(os.path.join(wd, "apbs.in")) as f_in:
        e_blk = parse_apbs_input(f_in.read(), base_dir=wd).elecs[0]
    mol = read_pqr(os.path.join(wd, "mol.pqr"))
    prob = run_mod._level_problem(e_blk, mol, grid, jnp.float64, None,
                                  run_mod._constants(e_blk, "apbs"))[0]
    mask = interior_mask(grid)
    u_a = jnp.asarray(pot.data, jnp.float64)
    if ions:
        qj, sj = ion_terms([z for z, _, _ in ions], [c for _, c, _ in ions])
        ionterm = prob.kbar2 * ion_f(u_a, qj, sj)
    else:
        ionterm = jnp.zeros_like(u_a)
    r_a = (apply_operator(u_a, prob.eps_x, prob.eps_y, prob.eps_z, jnp.zeros_like(u_a), grid.h)
           + ionterm - prob.b) * mask
    relres = float(jnp.linalg.norm(r_a) / jnp.linalg.norm(prob.b * mask))
    e_a = log["energy_kJ"] / APBS_KT_KJ
    rep = {"case": case, "srfm": srfm, "ions": ions, "qscale": qscale,
           "field": compare_fields(u_j, pot.data, np.zeros(grid.shape, bool)),
           "apbs_pot_relres_under_jax_nonlinear_operator": relres,
           "energy_kT": {"jax": res["energy_kT"], "apbs": e_a, "diff": res["energy_kT"] - e_a},
           "components_kT": {"jax": res.get("npbe"), "apbs_log": comp_a},
           "converged": res["converged"]}
    with open(os.path.join(wd, "report.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


DERIVED_KINDS = ("lap", "edens", "ndens", "qdens", "smol", "sspl", "vdw", "ivdw")


def derived_compare(case, equation, salt):
    """Phase 4.4 派生场 (计划 2026-12-04-jaxpbsa-2-0-derived-fields.md): APBS 写出的
    lap/edens/ndens/qdens/smol/sspl/vdw/ivdw 与 run_input (APBS 常数) 对拍; 另把 APBS 的 pot
    喂给本方公式 (固定电势检验), 隔离公式差与势差。"""
    import jaxpbsa  # noqa: F401
    import jaxpbsa.apbs.run as run_mod
    from jaxpbsa.apbs import derived
    from jaxpbsa.apbs.input import parse_apbs_input
    from jaxpbsa.apbs.maps import grid_from_dx
    from jaxpbsa.formats.dx import read_dx
    from jaxpbsa.formats.pqr import read_pqr, write_pqr
    coords, q, radii, n, h = case_atoms(case)
    wd = os.path.join(OUT, f"{case}_derived_{equation}" + (f"_salt{salt:g}" if salt > 0 else ""))
    os.makedirs(wd, exist_ok=True)
    write_pqr(os.path.join(wd, "mol.pqr"), coords, q, radii)
    center = 0.5 * (coords.min(0) + coords.max(0))
    tpl = TEMPLATE.replace("    lpbe\n", f"    {equation}\n" + (
        f"    ion charge 1 conc {salt} radius 2.0\n    ion charge -1 conc {salt} radius 2.0\n"
        if salt > 0 else ""))
    for wline in ("charge", "dielx", "diely", "dielz"):
        tpl = tpl.replace(f"    write {wline} dx {wline}\n", "")
    tpl = tpl.replace("    write pot dx pot\n", "    write pot dx pot\n" + "".join(
        f"    write {k} dx {k}\n" for k in DERIVED_KINDS))
    with open(os.path.join(wd, "apbs.in"), "w") as f:
        f.write(tpl.format(n=n, h=h, cx=center[0], cy=center[1], cz=center[2]))
    p = subprocess.run([APBS, "apbs.in"], cwd=wd, capture_output=True, text=True)
    with open(os.path.join(wd, "apbs.log"), "w") as f:
        f.write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    if p.returncode != 0:
        raise SystemExit(f"APBS 退出码 {p.returncode}, 见 {wd}/apbs.log")
    jdir = os.path.join(wd, "jax")
    os.makedirs(jdir, exist_ok=True)
    run_mod.run_input(os.path.join(wd, "apbs.in"), out_dir=jdir, precision=64, tol=1e-10,
                      max_iter=50000, constants="apbs")
    pot_a = read_dx(os.path.join(wd, "pot.dx"))
    grid = grid_from_dx(pot_a)
    with open(os.path.join(wd, "apbs.in")) as f_in:
        e_blk = parse_apbs_input(f_in.read(), base_dir=wd).elecs[0]
    mol = read_pqr(os.path.join(wd, "mol.pqr"))

    class _Sol:  # 固定电势检验: 用 APBS 写出的势
        u = pot_a.data
    rep = {"case": case, "equation": equation, "salt": salt, "fields": {}}
    for k in DERIVED_KINDS:
        a = read_dx(os.path.join(wd, f"{k}.dx")).data
        j = read_dx(os.path.join(jdir, f"{k}.dx")).data
        fixed = run_mod._derived_field(k, e_blk, mol, grid, _Sol)
        peak = float(np.max(np.abs(a)))
        ent = {"apbs_peak": peak,
               "max_abs_diff": float(np.max(np.abs(j - a))),
               "max_rel_to_peak": float(np.max(np.abs(j - a)) / peak) if peak > 0 else None,
               "fixed_pot_max_abs_diff": float(np.max(np.abs(fixed - a))),
               "fixed_pot_max_rel_to_peak": float(np.max(np.abs(fixed - a)) / peak) if peak > 0 else None}
        if k in ("smol", "vdw", "ivdw"):
            ent["n_points_differ"] = int(np.sum(j != a))
            ent["n_points"] = int(a.size)
        rep["fields"][k] = ent
    with open(os.path.join(wd, "report.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


APOLAR_TEMPLATE = """read
    mol pqr mol.pqr
end
apolar name np
    bconc {bconc}
    dpos 0.2
    gamma {gamma}
    grid {h} {h} {h}
    mol 1
    press {press}
    sdens 10.0
    srad 1.4
    srfm sacc
    swin 0.5
    temp 298.15
    calcenergy total
    calcforce no
end
print apolEnergy np end
quit
"""


def apolar_compare(case, h, gamma, press):
    """Phase 4.4 APOLAR E1 (计划 2026-12-04-jaxpbsa-2-0-apolar.md): 逐原子 SASA (12 位)、
    总非极性能 (12 位)、总 SASA / SAV (%g) 与 APBS 3.4.1 对拍。"""
    import jaxpbsa.apbs.run as run_mod
    from jaxpbsa.formats.pqr import write_pqr
    coords, q, radii, _, _ = case_atoms(case)
    wd = os.path.join(OUT, f"{case}_apolar_h{h:g}_g{gamma:g}_p{press:g}")
    os.makedirs(wd, exist_ok=True)
    write_pqr(os.path.join(wd, "mol.pqr"), coords, q, radii)
    with open(os.path.join(wd, "apbs.in"), "w") as f:
        f.write(APOLAR_TEMPLATE.format(bconc=0.0, gamma=gamma, press=press, h=h))
    p = subprocess.run([APBS, "apbs.in"], cwd=wd, capture_output=True, text=True)
    with open(os.path.join(wd, "apbs.log"), "w") as f:
        f.write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    if p.returncode != 0:
        raise SystemExit(f"APBS 退出码 {p.returncode}, 见 {wd}/apbs.log")
    t = p.stdout
    sasa_a = np.full(len(q), np.nan)
    for m in re.finditer(r"SASA for atom (\d+): ([-+0-9.Ee]+)", t):
        sasa_a[int(m.group(1))] = float(m.group(2))
    num = lambda pat: float(re.findall(pat, t)[-1])
    a_tot = num(r"Total non-polar energy = ([-+0-9.Ee]+)")
    a_print = num(r"Global net APOL energy = ([-+0-9.Ee]+)")
    a_sasa = num(r"Total solvent accessible surface area: ([-+0-9.Ee]+)")
    a_sav = num(r"Total solvent accessible volume: ([-+0-9.Ee]+)")
    res = run_mod.run_input(os.path.join(wd, "apbs.in"))[-1]
    sj = np.asarray(res["sasa_atom_A2"])
    rep = {"case": case, "grid": h, "gamma": gamma, "press": press,
           "sasa_atom_max_abs_diff_A2": float(np.max(np.abs(sj - sasa_a))),
           "sasa_atom_max_rel_diff": float(np.max(np.abs(sj - sasa_a) / np.where(sasa_a > 0, sasa_a, 1.0))),
           "sasa_total": {"jax": res["sasa_A2"], "apbs_%g": a_sasa},
           "sav_total": {"jax": res["sav_A3"], "apbs_%g": a_sav,
                         "rel_diff": (res["sav_A3"] - a_sav) / a_sav if a_sav else None},
           "energy_kJ_mol": {"jax": res["energy_kJ_mol"], "apbs": a_tot, "apbs_print": a_print,
                             "diff": res["energy_kJ_mol"] - a_tot}}
    with open(os.path.join(wd, "report.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


#: E2 算例: 参数文件里存在的 ALA 原子名, 几何为人工构造 (只要求原子不重叠)
ALAFRAG = [("N", -1.20, 0.40, 0.10), ("CA", 0.00, 0.00, 0.00), ("CB", 0.30, -1.45, 0.20),
           ("C", 1.20, 0.90, -0.10), ("O", 1.10, 2.10, 0.20), ("H", -1.95, -0.25, 0.05),
           ("HA", -0.10, 0.35, 1.02)]
PARM94 = os.path.join(ROOT, "experiments", "2026-12-01_jaxpbsa2_apbs_src",
                      "apbs-1fcfba717d00ec2af6691d27b1ba4168ae60c9b0", "tools", "conversion",
                      "param", "vparam", "vparam-amber-parm94.dat")


def wca_compare(h, bconc, gamma, press):
    """Phase 4.4 APOLAR E2: read parm flat + WCA, 逐原子 WCA / SASA (12 位) 与总能对拍。"""
    import jaxpbsa.apbs.run as run_mod
    wd = os.path.join(OUT, f"alafrag_apolar_wca_h{h:g}_b{bconc:g}")
    os.makedirs(wd, exist_ok=True)
    with open(os.path.join(wd, "mol.pqr"), "w") as f:
        for i, (nm, x, y, z) in enumerate(ALAFRAG, 1):
            f.write(f"ATOM  {i:5d} {nm:>4s} ALA A   1    {x:8.3f}{y:8.3f}{z:8.3f}  0.0000 1.0000\n")
    tpl = APOLAR_TEMPLATE.format(bconc=bconc, gamma=gamma, press=press, h=h).replace(
        "    mol pqr mol.pqr\n", f"    mol pqr mol.pqr\n    parm flat {PARM94}\n")
    with open(os.path.join(wd, "apbs.in"), "w") as f:
        f.write(tpl)
    p = subprocess.run([APBS, "apbs.in"], cwd=wd, capture_output=True, text=True)
    with open(os.path.join(wd, "apbs.log"), "w") as f:
        f.write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    if p.returncode != 0:
        raise SystemExit(f"APBS 退出码 {p.returncode}, 见 {wd}/apbs.log")
    t = p.stdout
    n = len(ALAFRAG)
    grab = lambda pat: np.array([float(m.group(2)) for m in sorted(re.finditer(pat, t),
                                                                     key=lambda m: int(m.group(1)))][-n:])
    wca_a = grab(r"WCA energy for atom (\d+): ([-+0-9.Ee]+)")
    sasa_a = grab(r"SASA for atom (\d+): ([-+0-9.Ee]+)")
    a_tot = float(re.findall(r"Total non-polar energy = ([-+0-9.Ee]+)", t)[-1])
    res = run_mod.run_input(os.path.join(wd, "apbs.in"))[-1]
    wj, sj = np.asarray(res["wca_atom_kJ_mol"]), np.asarray(res["sasa_atom_A2"])
    rep = {"grid": h, "bconc": bconc, "gamma": gamma, "press": press,
           "wca_atom_max_abs_diff": float(np.max(np.abs(wj - wca_a))),
           "wca_atom_max_rel_diff": float(np.max(np.abs(wj - wca_a) / np.abs(wca_a))),
           "wca_total": {"jax": res["wca_kJ_mol"], "apbs_sum_atoms": float(wca_a.sum())},
           "sasa_atom_max_abs_diff": float(np.max(np.abs(sj - sasa_a))),
           "energy_kJ_mol": {"jax": res["energy_kJ_mol"], "apbs": a_tot, "diff": res["energy_kJ_mol"] - a_tot}}
    with open(os.path.join(wd, "report.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


def apolar_force_compare(h, bconc, gamma, press):
    """Phase 4.4 APOLAR E3: calcforce comps + PRINT apolForce 的逐原子 sasa/sav/wca/tot (12 位) 对拍。"""
    import jaxpbsa.apbs.run as run_mod
    wd = os.path.join(OUT, f"alafrag_apolar_force_h{h:g}_b{bconc:g}")
    os.makedirs(wd, exist_ok=True)
    with open(os.path.join(wd, "mol.pqr"), "w") as f:
        for i, (nm, x, y, z) in enumerate(ALAFRAG, 1):
            f.write(f"ATOM  {i:5d} {nm:>4s} ALA A   1    {x:8.3f}{y:8.3f}{z:8.3f}  0.0000 1.0000\n")
    tpl = (APOLAR_TEMPLATE.format(bconc=bconc, gamma=gamma, press=press, h=h)
           .replace("    mol pqr mol.pqr\n", f"    mol pqr mol.pqr\n    parm flat {PARM94}\n")
           .replace("calcforce no", "calcforce comps")
           .replace("print apolEnergy np end\n", "print apolEnergy np end\nprint apolForce np end\n"))
    with open(os.path.join(wd, "apbs.in"), "w") as f:
        f.write(tpl)
    p = subprocess.run([APBS, "apbs.in"], cwd=wd, capture_output=True, text=True)
    with open(os.path.join(wd, "apbs.log"), "w") as f:
        f.write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    if p.returncode != 0:
        raise SystemExit(f"APBS 退出码 {p.returncode}, 见 {wd}/apbs.log")
    t = p.stdout[p.stdout.rfind("print APOL force"):]
    n = len(ALAFRAG)
    a = {k: np.full((n, 3), np.nan) for k in ("sasa", "sav", "wca", "tot")}
    for m in re.finditer(r"^\s+(sasa|sav|wca|tot)\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$", t, re.M):
        a[m.group(1)][int(m.group(2))] = [float(m.group(3)), float(m.group(4)), float(m.group(5))]
    res = run_mod.run_input(os.path.join(wd, "apbs.in"))[-1]
    pj = res["prints"][1]["force_kJ_mol_A"]
    rep = {"grid": h, "bconc": bconc, "gamma": gamma, "press": press, "components": {}}
    for k in ("sasa", "sav", "wca", "tot"):
        j = np.asarray(pj[k])
        d = np.abs(j - a[k])
        peak = float(np.max(np.abs(a[k])))
        rep["components"][k] = {"apbs_peak": peak, "max_abs_diff": float(np.max(d)),
                                "max_rel_to_peak": float(np.max(d) / peak) if peak else None}
    with open(os.path.join(wd, "report.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


def main():
    case = sys.argv[1]
    if case == "alafrag" and "--apolforce" in sys.argv:  # E3: alafrag --apolforce H BCONC G P
        k = sys.argv.index("--apolforce")
        apolar_force_compare(*(float(x) for x in sys.argv[k + 1:k + 5]))
        return
    if case == "alafrag" and "--wca" in sys.argv:  # Phase 4.4 APOLAR E2: alafrag --wca H BCONC G P
        k = sys.argv.index("--wca")
        wca_compare(*(float(x) for x in sys.argv[k + 1:k + 5]))
        return
    if "--apolar" in sys.argv:  # Phase 4.4 APOLAR E1: --apolar H GAMMA PRESS
        k = sys.argv.index("--apolar")
        apolar_compare(case, float(sys.argv[k + 1]), float(sys.argv[k + 2]), float(sys.argv[k + 3]))
        return
    if "--derived" in sys.argv:  # Phase 4.4 派生场: --derived lpbe|npbe [--salt C]
        k = sys.argv.index("--derived")
        salt_d = float(sys.argv[sys.argv.index("--salt") + 1]) if "--salt" in sys.argv else 0.0
        derived_compare(case, sys.argv[k + 1], salt_d)
        return
    if "--npbe" in sys.argv:  # Phase 4.4 npbe: --npbe SRFM [--ions z:c:r,...] [--qscale k]
        k = sys.argv.index("--npbe")
        ions = []
        if "--ions" in sys.argv:
            spec = sys.argv[sys.argv.index("--ions") + 1]
            ions = [tuple(float(x) for x in item.split(":")) for item in spec.split(",") if item]
        qs = float(sys.argv[sys.argv.index("--qscale") + 1]) if "--qscale" in sys.argv else 1.0
        npbe_compare(case, sys.argv[k + 1], ions, qs)
        return
    if "--force" in sys.argv:  # Phase 4.4 calcforce: --force SRFM CHGM [--salt C]
        k = sys.argv.index("--force")
        salt_f = float(sys.argv[sys.argv.index("--salt") + 1]) if "--salt" in sys.argv else 0.0
        force_compare(case, sys.argv[k + 1], sys.argv[k + 2], salt_f)
        return
    mode = sys.argv[sys.argv.index("--mode") + 1] if "--mode" in sys.argv else "fixed"
    # Task 3.4: --salt C 加一对 ±1 离子 (各 C M, 半径 2.0 Å) → I = C
    salt = float(sys.argv[sys.argv.index("--salt") + 1]) if "--salt" in sys.argv else 0.0
    bcfl = sys.argv[sys.argv.index("--bcfl") + 1] if "--bcfl" in sys.argv else "zero"  # Task 3.5
    chgm = sys.argv[sys.argv.index("--chgm") + 1] if "--chgm" in sys.argv else "spl0"
    if chgm not in ("spl0", "spl2", "spl4"):
        raise SystemExit(f"未知 chgm {chgm!r}; 可选 spl0/spl2/spl4")
    auto = (float(sys.argv[sys.argv.index("--auto") + 1]), float(sys.argv[sys.argv.index("--auto") + 2])) \
        if "--auto" in sys.argv else None
    if auto is not None:
        mode = "mgauto"
    import jax.numpy as jnp
    import jaxpbsa  # noqa: F401  (打开 x64)
    from jaxpbsa.apbs.maps import faces_from_apbs, grid_from_dx, rho_from_apbs
    from jaxpbsa.constants import BJERRUM_VAC, debye_kappa2
    from jaxpbsa.formats.dx import read_dx
    from jaxpbsa.formats.pqr import write_pqr
    from jaxpbsa.pb.charges import assign_density, assign_density_bspline, interpolate
    from jaxpbsa.pb.observables import state_energy_kT, state_energy_volume_kT
    from jaxpbsa.pb.operator import apply_operator, interior_mask
    from jaxpbsa.pb.single_state import SolveConfig, solve_state
    from jaxpbsa.pb.standalone import problem_from_maps
    from jaxpbsa.pb.surface import build_maps
    from jaxpbsa.apbs.surface_mol import ion_access_apbs, mol_faces_apbs, smol_smooth

    coords, q, radii, n, h = case_atoms(case)
    wd = os.path.join(OUT, f"{case}_{mode}" + (f"_salt{salt:g}" if salt > 0 else "")
                      + (f"_{bcfl}" if bcfl != "zero" else "")
                      + (f"_{chgm}" if chgm != "spl0" else ""))
    os.makedirs(wd, exist_ok=True)
    write_pqr(os.path.join(wd, "mol.pqr"), coords, q, radii)
    center = 0.5 * (coords.min(0) + coords.max(0))
    with open(os.path.join(wd, "apbs.in"), "w") as f:
        tpl = TEMPLATE.replace("srfm mol", "srfm smol") if mode == "apbssmol" else TEMPLATE
        if mode in ("apbsspl2", "apbsspl4"):  # Phase 4.4: srfm spl2/spl4 (swin 0.3 沿用模板)
            tpl = tpl.replace("srfm mol", f"srfm {mode[4:]}")
        tpl = tpl.replace("bcfl zero", f"bcfl {bcfl}")
        if chgm != "spl0":
            tpl = tpl.replace("chgm spl0", f"chgm {chgm}")
        if auto is not None:
            tpl = tpl.replace("mg-manual", "mg-auto")
            tpl = tpl.replace("    grid {h} {h} {h}\n", "")
            tpl = tpl.replace("    gcent {cx:.6f} {cy:.6f} {cz:.6f}\n",
                              f"    cglen {auto[0]} {auto[0]} {auto[0]}\n"
                              f"    fglen {auto[1]} {auto[1]} {auto[1]}\n"
                              "    cgcent {cx:.6f} {cy:.6f} {cz:.6f}\n"
                              f"    fgcent {{fx:.6f}} {{cy:.6f}} {{cz:.6f}}\n")
        if salt > 0:
            tpl = tpl.replace("    lpbe\n", f"    lpbe\n    ion charge 1 conc {salt} radius 2.0\n"
                                            f"    ion charge -1 conc {salt} radius 2.0\n")
            tpl = tpl.replace("    write dielz dx dielz\n", "    write dielz dx dielz\n    write kappa dx kappa\n")
        if isinstance(n, tuple):  # 非立方网格（s4complex）
            tpl = tpl.replace("dime {n} {n} {n}", "dime {} {} {}".format(*n))
        f.write(tpl.format(n=n, h=h, cx=center[0], cy=center[1], cz=center[2],
                           fx=center[0] + 1.5))
    p = subprocess.run([APBS, "apbs.in"], cwd=wd, capture_output=True, text=True)
    with open(os.path.join(wd, "apbs.log"), "w") as f:
        f.write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    if p.returncode != 0:
        raise SystemExit(f"APBS 退出码 {p.returncode}, 见 {wd}/apbs.log")
    io_mc = os.path.join(wd, "io.mc")
    log = parse_apbs_log(p.stdout + (open(io_mc).read() if os.path.exists(io_mc) else ""))

    pot = read_dx(os.path.join(wd, "pot.dx"))
    grid = grid_from_dx(pot)  # 以 APBS 实际网格为准 (Review Focus 2)
    if auto is not None:
        # 审查修复第 5 条: JAX 输出写到 jax/ 子目录, 不覆盖 APBS 的 DX; JAX 用 APBS 常数求解,
        # 势与能量直接比 (无盐、bcfl zero 时等价于旧的整体缩放; 有盐或 sdh/mdh 时整体缩放不成立)。
        import jaxpbsa.apbs.run as run_mod
        from jaxpbsa.apbs.input import parse_apbs_input
        from jaxpbsa.formats.pqr import read_pqr
        jdir = os.path.join(wd, "jax")
        os.makedirs(jdir, exist_ok=True)
        jax_res = run_mod.run_input(os.path.join(wd, "apbs.in"), out_dir=jdir, precision=64,
                                    tol=1e-10, max_iter=50000, constants="apbs")[0]
        u_j = read_dx(os.path.join(jdir, "pot.dx")).data
        apbs_levels = re.findall(r"Grid spacings:\s*([-+0-9.Ee]+) x ([-+0-9.Ee]+) x ([-+0-9.Ee]+).*?"
                                 r"Grid lengths:\s*([-+0-9.Ee]+) x ([-+0-9.Ee]+) x ([-+0-9.Ee]+).*?"
                                 r"Grid center:\s*\(([-+0-9.Ee]+), ([-+0-9.Ee]+), ([-+0-9.Ee]+)\)", p.stdout, re.S)
        e_j = jax_res["energy_kT"]
        e_a = log["energy_kJ"] / APBS_KT_KJ
        level_diffs = []
        for ref, got in zip(apbs_levels, jax_res["levels"]):
            ref_h, ref_len = float(ref[0]), float(ref[3])
            ref_center = np.array([float(v) for v in ref[6:9]])
            level_diffs.append({"h": abs(got["h"] - ref_h),
                                "length": abs((got["shape"][0] - 1) * got["h"] - ref_len),
                                "center": float(np.max(np.abs(np.asarray(got["origin"]) + 0.5 * (got["shape"][0] - 1) * got["h"] - ref_center)))})
        # APBS 最细层势在 JAX 最细层算子 (APBS 常数) 下的相对残差: 只看内点, 壳层由各自的粗势给
        with open(os.path.join(wd, "apbs.in")) as f_in:
            e_blk = parse_apbs_input(f_in.read(), base_dir=wd).elecs[0]
        mol = read_pqr(os.path.join(wd, "mol.pqr"))
        fine_prob = run_mod._level_problem(e_blk, mol, grid, jnp.float64, None,
                                           run_mod._constants(e_blk, "apbs"))[0]
        u_a = jnp.asarray(pot.data, jnp.float64)
        mask = interior_mask(grid)
        r_a = (fine_prob.b - apply_operator(u_a, fine_prob.eps_x, fine_prob.eps_y, fine_prob.eps_z,
                                            fine_prob.kbar2, grid.h)) * mask
        relres = float(jnp.sqrt(jnp.sum(r_a ** 2)) / jnp.sqrt(jnp.sum((fine_prob.b * mask) ** 2)))
        rep = {"case": case, "mode": mode, "auto": auto, "bcfl": bcfl, "salt": salt,
               "constants": "apbs", "apbs_levels": apbs_levels, "jax_levels": jax_res["levels"],
               "level_diffs": level_diffs,
               "field": compare_fields(u_j, pot.data, np.zeros(grid.shape, bool)),
               "apbs_pot_relres_under_jax_operator": relres,
               "energy_kT": {"jax": e_j, "apbs": e_a, "diff": e_j - e_a},
               "converged": jax_res["converged"]}
        with open(os.path.join(wd, "report.json"), "w") as f:
            json.dump(rep, f, indent=1)
        print(json.dumps(rep, indent=1))
        return
    dims = n if isinstance(n, tuple) else (n, n, n)
    req_origin = tuple(float(center[i] - 0.5 * (dims[i] - 1) * h) for i in range(3))
    F64 = jnp.float64
    c = jnp.asarray(coords, F64); qq = jnp.asarray(q, F64); rr = jnp.asarray(radii, F64)
    dielx, diely, dielz = (read_dx(os.path.join(wd, f"diel{a}.dx")) for a in "xyz")
    ex_a, ey_a, ez_a = faces_from_apbs(dielx, diely, dielz, grid)
    rho_a = rho_from_apbs(read_dx(os.path.join(wd, "charge.dx")), grid)
    rho_j = np.asarray(assign_density(c, qq, grid) if chgm == "spl0"
                       else assign_density_bspline(c, qq, grid, int(chgm[-1])))
    face_mismatch = None
    if mode == "fixed":
        ex, ey, ez, rho = ex_a, ey_a, ez_a, rho_a
    elif mode == "apbssmol":
        # Phase 3 Task 3.3: srfm smol = mol + 九点调和平滑; DX 只有 6 位有效数字, 比最大相对差
        full = smol_smooth(*mol_faces_apbs(coords, radii, grid, 1.0, 78.54, 1.4, 10.0, 2.0 if salt > 0 else 0.0))
        ex, ey, ez = full[0][:-1], full[1][:, :-1], full[2][:, :, :-1]
        rho = rho_j
        face_mismatch = {"face_max_rel_diff": float(max(
            np.max(np.abs(m - a) / a) for m, a in zip(full, (dielx.data, diely.data, dielz.data))))}
    elif mode in ("apbsspl2", "apbsspl4"):
        # Phase 4.4: 复现 APBS srfm spl2/spl4 的面介电; APBS DX 只写 7 位有效数字 (%12.6e),
        # 逐面比较相对差, 判据是 DX 输出精度
        from jaxpbsa.apbs.surface_spline import spline_faces_access_apbs
        *full, spl_access = spline_faces_access_apbs(coords, radii, grid, 1.0, 78.54, 0.3,
                                                     2.0 if salt > 0 else 0.0, salt, int(mode[-1]))
        ex, ey, ez = full[0][:-1], full[1][:, :-1], full[2][:, :, :-1]
        rho = rho_j
        rel = [np.abs(m - a) / np.abs(a) for m, a in zip(full, (dielx.data, diely.data, dielz.data))]
        face_mismatch = {"face_max_rel_diff": float(max(r.max() for r in rel)),
                         "faces_in_transition": int(sum(np.sum((m > 1.0) & (m < 78.54)) for m in full)),
                         "n_faces": int(sum(m.size for m in full))}
    elif mode == "apbsmol":
        # Phase 3 Task 3.2: 复现 APBS srfm mol 的面介电, 逐面与 APBS 写出的 dielx/y/z 比 (全 nx 层布局)
        full = mol_faces_apbs(coords, radii, grid, 1.0, 78.54, 1.4, 10.0, 2.0 if salt > 0 else 0.0)
        ex, ey, ez = full[0][:-1], full[1][:, :-1], full[2][:, :, :-1]
        rho = rho_j
        face_mismatch = face_mismatch_report(full, (dielx.data, diely.data, dielz.data),
                                             coords, radii, grid, 1.4, 10.0, 2.0 if salt > 0 else 0.0)
    else:
        m = build_maps(c, rr, grid, 1.0, 78.54, 1.4, 2.0, 0.0)
        ex, ey, ez, rho = (np.asarray(m["eps_x"]), np.asarray(m["eps_y"]),
                           np.asarray(m["eps_z"]), rho_j)
    kbar2 = None
    salt_rep = None
    if salt > 0:
        kappa_a = read_dx(os.path.join(wd, "kappa.dx")).data
        access_j = (spl_access if mode in ("apbsspl2", "apbsspl4")
                    else ion_access_apbs(coords, radii, grid, 2.0, salt))
        zk_j = 78.54 * debye_kappa2(salt, 78.54)
        kbar2 = jnp.asarray(zk_j * (kappa_a if mode == "fixed" else access_j), F64)
        salt_rep = {"ionic_strength_M": salt, "zkappa2_jax": zk_j, "zkappa2_apbs": log.get("zkappa2"),
                    "zkappa2_ratio": zk_j / log["zkappa2"] if "zkappa2" in log else None,
                    "access_mismatch": int(np.sum(access_j != kappa_a)), "access_nodes": int(kappa_a.size),
                    "access_max_abs_diff": float(np.max(np.abs(access_j - kappa_a)))}
    u_bc = u_bc_apbs = None
    bc_rep = None
    if bcfl != "zero":
        from jaxpbsa.pb.boundary import apbs_lb, mdh_boundary_values, sdh_boundary_values
        from jaxpbsa.pb.operator import shell_indices
        pts, flat = shell_indices(grid)
        pts = jnp.asarray(pts, F64)
        k_j = float(np.sqrt(78.54 * debye_kappa2(salt, 78.54) / 78.54)) if salt > 0 else 0.0
        k_a = float(np.sqrt(log["zkappa2"] / 78.54)) if salt > 0 else 0.0

        def _bc(kappa, lb):
            if bcfl == "sdh":
                return sdh_boundary_values(pts, c, qq, rr, 1.0, 78.54, kappa, lb=lb)
            return mdh_boundary_values(pts, c, qq, rr, 78.54, kappa, lb=lb)

        def _field(vals):
            return jnp.zeros(grid.shape, F64).reshape(-1).at[flat].set(vals).reshape(grid.shape)

        ub_j, ub_a = _bc(k_j, BJERRUM_VAC), _bc(k_a, apbs_lb())
        u_bc, u_bc_apbs = _field(ub_j), _field(ub_a)
        shell_apbs = pot.data.reshape(-1)[np.asarray(flat)]
        peak = float(np.max(np.abs(shell_apbs)))
        bc_rep = {"bcfl": bcfl, "apbs_lb": apbs_lb(),
                  "apbs_lb_vs_zmagic_over_4pi": apbs_lb() / (log["zmagic"] / (4 * np.pi)) if "zmagic" in log else None,
                  "shell_peak_apbs": peak,
                  "shell_max_abs_diff_apbs_constants": float(np.max(np.abs(np.asarray(ub_a) - shell_apbs))),
                  "shell_max_rel_to_peak_apbs_constants": float(np.max(np.abs(np.asarray(ub_a) - shell_apbs))) / peak}
    prob = problem_from_maps(grid, jnp.asarray(rho, F64), ex, ey, ez, kbar2=kbar2, u_bc=u_bc)
    sol = solve_state(prob, grid, SolveConfig(tol=1e-10, max_iter=50000))
    u_a = jnp.asarray(pot.data, F64)
    # APBS 势在 JAX 算子下的真实残差: fixed 模式下直接检验"同一离散算子"
    mask = interior_mask(grid)
    r_apbs = (prob.b - apply_operator(u_a, prob.eps_x, prob.eps_y, prob.eps_z, prob.kbar2, grid.h)) * mask
    bn = float(jnp.sqrt(jnp.sum((prob.b * mask) ** 2)))
    iface = interface_nodes(np.asarray(ex), np.asarray(ey), np.asarray(ez))
    e_j = float(state_energy_volume_kT(sol.u, jnp.asarray(rho, F64), grid)
                if chgm == "spl2" else state_energy_kT(sol.u, c, qq, grid))
    e_a = log.get("energy_kJ", float("nan")) / APBS_KT_KJ
    rep = {
        "case": case, "mode": mode, "apbs": APBS, "apbs_version": "3.4.1",
        "grid_requested": {"dime": list(n) if isinstance(n, tuple) else n, "h": h, "origin": req_origin},
        "grid_actual": {"shape": grid.shape, "h": grid.h, "origin": grid.origin},
        "source_scale_jax_over_apbs": 4 * np.pi * BJERRUM_VAC / log["zmagic"] if "zmagic" in log else None,
        "charge_map_max_abs_diff": float(np.max(np.abs(rho_j - rho_a))),
        "charge_total_apbs": float(rho_a.sum() * grid.h ** 3), "charge_total_input": float(q.sum()),
        "face_fraction_differ": float(np.mean(np.concatenate([
            (np.asarray(ex) != ex_a).ravel(), (np.asarray(ey) != ey_a).ravel(),
            (np.asarray(ez) != ez_a).ravel()]))),
        "jax": {"iters": int(sol.iters), "relres": float(sol.relres), "converged": bool(sol.converged)},
        "apbs_pot_relres_under_jax_operator": float(jnp.sqrt(jnp.sum(r_apbs ** 2))) / bn,
        "field": compare_fields(np.asarray(sol.u), pot.data, iface),
        "atom_pot_max_abs_diff": float(np.max(np.abs(
            np.asarray(interpolate(sol.u, c, grid)) - np.asarray(interpolate(u_a, c, grid))))),
        "energy_kT": {"jax": e_j, "apbs": e_a, "diff": e_j - e_a},
    }
    if face_mismatch is not None:
        rep["face_mismatch"] = face_mismatch
    if salt_rep is not None:
        rep["salt"] = salt_rep
    if bc_rep is not None:
        rep["boundary"] = bc_rep
    # 源项常数比 (4π·l_B,vac / zmagic) 单独剥离: 线性方程的势与能量都按它等比缩放,
    # 缩放后剩下的差才是离散、边界与迭代误差。原始指标保留在上面。
    s = rep["source_scale_jax_over_apbs"]
    if s and salt > 0:
        # 有盐时 κ̄² 也带同一套常数, 势不再等比缩放: 改用 APBS 常数 (源项 ÷ s, κ̄² = APBS zkappa2 × APBS 可及度)
        # 再解一次, 剩下的差才是离散、边界与迭代误差。
        # 可及度: fixed 用 APBS 写出的图, 其余用本方的图 (mol 模式两者逐点相同, 见 §7)
        prob2 = prob._replace(b=prob.b / s, kbar2=jnp.asarray(
            log["zkappa2"] * (kappa_a if mode == "fixed" else access_j), F64))
        if u_bc_apbs is not None:
            prob2 = prob2._replace(u_bc=u_bc_apbs)
        sol2 = solve_state(prob2, grid, SolveConfig(tol=1e-10, max_iter=50000))
        bn2 = float(jnp.sqrt(jnp.sum((prob2.b * mask) ** 2)))
        rep["apbs_constants_resolve"] = {
            "converged": bool(sol2.converged),
            "field": compare_fields(np.asarray(sol2.u), pot.data, iface),
            "apbs_pot_relres_under_jax_operator": float(jnp.sqrt(jnp.sum(
                ((prob2.b - apply_operator(u_a, prob2.eps_x, prob2.eps_y, prob2.eps_z,
                                           prob2.kbar2, grid.h)) * mask) ** 2))) / bn2,
            "energy_kT_diff": float(state_energy_volume_kT(sol2.u, jnp.asarray(rho, F64), grid)
                                    if chgm == "spl2" else state_energy_kT(sol2.u, c, qq, grid)) - e_a,
        }
    elif s:
        rep["scaled_by_source_ratio"] = {
            "field": compare_fields(np.asarray(sol.u) / s, pot.data, iface),
            "apbs_pot_relres_under_jax_operator": float(jnp.sqrt(jnp.sum(
                ((prob.b / s - apply_operator(u_a, prob.eps_x, prob.eps_y, prob.eps_z,
                                              prob.kbar2, grid.h)) * mask) ** 2))) / (bn / s),
            "energy_kT_diff": e_j / s - e_a,
        }
    with open(os.path.join(wd, "report.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
