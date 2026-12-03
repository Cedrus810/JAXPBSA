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
OUT = os.path.join(ROOT, "experiments", "2026-12-01_jaxpbsa2_apbs_compare")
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


def main():
    case = sys.argv[1]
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
    req_origin = tuple(float(center[i] - 0.5 * (n - 1) * h) for i in range(3))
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
        access_j = ion_access_apbs(coords, radii, grid, 2.0, salt)
        zk_j = 78.54 * debye_kappa2(salt, 78.54)
        kbar2 = jnp.asarray(zk_j * (kappa_a if mode == "fixed" else access_j), F64)
        salt_rep = {"ionic_strength_M": salt, "zkappa2_jax": zk_j, "zkappa2_apbs": log.get("zkappa2"),
                    "zkappa2_ratio": zk_j / log["zkappa2"] if "zkappa2" in log else None,
                    "access_mismatch": int(np.sum(access_j != kappa_a)), "access_nodes": int(kappa_a.size)}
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
        "grid_requested": {"dime": n, "h": h, "origin": req_origin},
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
        prob2 = prob._replace(b=prob.b / s, kbar2=jnp.asarray(log["zkappa2"] * kappa_a, F64))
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
