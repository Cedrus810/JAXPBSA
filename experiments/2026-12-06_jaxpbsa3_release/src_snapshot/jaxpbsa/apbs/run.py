"""第一批 APBS 输入的 JAX 执行 (附录 §8 批次 1)。

srfm mol 用 apbs/surface_mol.py 复现 APBS 的面介电 (Phase 3 Task 3.2: 与 APBS 3.4.1 逐面一致,
experiments/2026-12-01_jaxpbsa2_apbs_compare/README.md §5)。JAXPBSA 自己的 binary SES 只在 MM/PBSA 路径上用。
面介电内部保留 APBS 布局 (nx×ny×nz, 半格偏移), 求解时取前 n−1 层, 写出时按 APBS 布局写全 n 层。
"""
from __future__ import annotations

import os

import jax.numpy as jnp
import numpy as np

from ..constants import BJERRUM_VAC, KT_TO_KCAL, debye_kappa2
from ..formats.dx import read_dx, write_dx
from ..formats.pqr import read_pqr
from ..pb.charges import assign_density, assign_density_bspline, inside_mask
from ..pb.grid import GridSpec
from ..pb.observables import (atom_energy_kT, dielectric_energy_kT, mobile_energy_kT, sample_grid,
                              state_energy_kT, state_energy_volume_kT)
from ..pb.single_state import SolveConfig, solve_state
from ..pb.boundary import mdh_boundary_values, sdh_boundary_values
from ..pb.focus import focus_energy_kT, focus_levels, interpolate_shell
from ..pb.operator import shell_indices
from ..pb.standalone import problem_from_maps
from .constants import apbs_kT_to_kJmol, apbs_lb, apbs_source_scale, apbs_zmagic, apbs_zkappa2
from .input import elec_spacing, ionic_strength, max_ion_radius, parse_apbs_input, unsupported_phase1
from .maps import faces_from_apbs, rho_from_apbs
from .surface_mol import ion_access_apbs, mol_faces_apbs, smol_smooth
from .surface_spline import spline_faces_access_apbs


class UnsupportedInput(ValueError):
    def __init__(self, msgs):
        super().__init__("\n".join(msgs))
        self.msgs = msgs


def _grid(e, mols) -> GridSpec:
    h = float(elec_spacing(e)[0])
    n = e.dime
    if e.gcent[0] == "mol":
        c = mols[e.gcent[1]].coords
        center = 0.5 * (c.min(axis=0) + c.max(axis=0))  # APBS gcent mol: 分子坐标范围中点
    else:
        center = np.asarray(e.gcent[1:], float)
    origin = tuple(float(center[i] - 0.5 * (n[i] - 1) * h) for i in range(3))
    return GridSpec(origin=origin, shape=tuple(n), h=h)


def _center(spec, mols):
    if spec[0] == "mol":
        c = mols[spec[1]].coords
        return 0.5 * (c.min(axis=0) + c.max(axis=0))
    return np.asarray(spec[1:], float)


def _constants(e, constants: str):
    """(源项比, zkappa2, 边界 Bjerrum 长度)。constants="jaxpbsa" 为本包常数 (默认, 行为不变);
    "apbs" 为 APBS 3.4.1 常数 (源项与盐项 cgs, 边界 SI; apbs/constants.py), 供逐值对拍。"""
    ion_I = ionic_strength(e)
    if constants == "apbs":
        return apbs_source_scale(), apbs_zkappa2(ion_I, e.sdie), apbs_lb()
    return 1.0, (float(e.sdie * debye_kappa2(ion_I, e.sdie)) if ion_I > 0 else 0.0), BJERRUM_VAC


def _assign_charge(e, coords, q, grid):
    if e.chgm == "spl0":
        return assign_density(coords, q, grid)
    return assign_density_bspline(coords, q, grid, int(e.chgm[-1]))


def _faces_and_access(e, mol, grid):
    """按 srfm 构图: mol/smol 走 surface_mol, spl2/spl4 走 surface_spline (Phase 4.4)。
    返回 APBS 全布局面介电三元组、离子可及度与说明。"""
    ion_I = ionic_strength(e)
    irad = max_ion_radius(e)
    if e.srfm in ("spl2", "spl4"):
        *full, access = spline_faces_access_apbs(mol.coords, mol.radii, grid, e.pdie, e.sdie,
                                                 e.swin, irad, ion_I, int(e.srfm[-1]))
        return tuple(full), access, f"srfm {e.srfm}: APBS 一致的 spline 面介电 (swin {e.swin} Å)"
    srad = 1.4 if e.srad is None else e.srad
    sdens = 10.0 if e.sdens is None else e.sdens  # APBS 默认 sdens 10
    full = mol_faces_apbs(mol.coords, mol.radii, grid, e.pdie, e.sdie, srad, sdens, irad)
    if e.srfm == "smol":  # vpmg.c fillcoCoefMolDiel: 先 mol, 再九点调和平滑
        full = smol_smooth(*full)
    access = ion_access_apbs(mol.coords, mol.radii, grid, irad, ion_I)
    return full, access, f"srfm {e.srfm}: APBS 一致的面介电 (探针 {srad} Å, sdens {sdens})"


def _level_problem(e, mol, grid, dt, u_bc=None, consts=None):
    coords = jnp.asarray(mol.coords, dt)
    q = jnp.asarray(mol.charges, dt)
    rho = _assign_charge(e, coords, q, grid)
    full, access, note = _faces_and_access(e, mol, grid)
    ex, ey, ez = (jnp.asarray(a, dt) for a in
                  (full[0][:-1], full[1][:, :-1], full[2][:, :, :-1]))
    src_scale, zkappa2, _ = consts if consts is not None else _constants(e, "jaxpbsa")
    prob = problem_from_maps(grid, rho, ex, ey, ez,
                             kbar2=jnp.asarray(zkappa2 * access, dt), u_bc=u_bc)
    if src_scale != 1.0:
        prob = prob._replace(b=prob.b * src_scale)
    notes = [note]
    return prob, full, access, notes


def _analytic_boundary(e, mol, grid, dt, zkappa2, lb=BJERRUM_VAC):
    if e.bcfl not in ("sdh", "mdh"):
        return None
    pts, flat = shell_indices(grid)
    kappa = float(np.sqrt(zkappa2 / e.sdie)) if zkappa2 > 0 else 0.0
    args = (jnp.asarray(pts, dt), jnp.asarray(mol.coords, dt),
            jnp.asarray(mol.charges, dt), jnp.asarray(mol.radii, dt))
    ub = (sdh_boundary_values(*args, e.pdie, e.sdie, kappa, lb=lb) if e.bcfl == "sdh"
          else mdh_boundary_values(*args, e.sdie, kappa, lb=lb))
    return jnp.zeros(grid.shape, dt).reshape(-1).at[flat].set(ub).reshape(grid.shape)


def _write_atompot(item, out_dir, u, coords, grid):
    fn = os.path.join(out_dir, f"{item.stem}.txt")
    values = np.asarray(sample_grid(u, coords, grid))
    with open(fn, "w") as f:
        f.write("# Data from JAXPBSA 2.0\n# \n# ATOM POTENTIALS\n# \n")
        for value in values:
            f.write(f"{value:12.6e}\n")
    return fn


def _component_outputs(e, sol, coords, q, rho, full, grid, constants, kbar2=None):
    if e.calcenergy != "comps":
        return {}
    zmagic = apbs_zmagic() if constants == "apbs" else 4.0 * np.pi * BJERRUM_VAC
    diel = float(dielectric_energy_kT(sol.u, full[0][:-1], full[1][:, :-1],
                                      full[2][:, :, :-1], grid, zmagic=zmagic))
    # APBS logs 0.5*qfEnergy under the label "Fixed charge energy".
    fixed = float(state_energy_volume_kT(sol.u, rho, grid)
                  if e.chgm == "spl2" or "charge" in e.usemap
                  else state_energy_kT(sol.u, coords, q, grid))
    atom_e = np.asarray(atom_energy_kT(sol.u, coords, q, grid))
    conversion = apbs_kT_to_kJmol()
    # 线性 PB 有盐时 APBS 的 mobile ≠ 0 (vpmg.c Vpmg_qmEnergyNONLIN 线性分支); 无盐为 0
    mobile = (float(mobile_energy_kT(sol.u, kbar2, grid, zmagic=zmagic))
              if kbar2 is not None else 0.0)
    components = {"fixed": fixed, "mobile": mobile, "dielectric": diel}
    return {
        "atom_potential_kT": np.asarray(sample_grid(sol.u, coords, grid)).tolist(),
        "atom_energy_kT": atom_e.tolist(),
        "energy_components_kT": components,
        "energy_components_kJ_mol": {k: v * conversion for k, v in components.items()},
    }


def _force_outputs(e, sol, mol, full, access, grid, constants, zkappa2):
    """calcforce total/comps: 按 APBS 公式 (apbs/forces_ref.py) 在本块电势上算 qf/db/ib。
    C1 测试已证明这三项等于离散能量对电荷图/面介电/κ̄² 的精确坐标导数。单位 kT/Å。"""
    if e.calcforce == "no":
        return {}
    from . import forces_ref
    zmagic = apbs_zmagic() if constants == "apbs" else 4.0 * np.pi * BJERRUM_VAC
    u = np.asarray(sol.u, np.float64)
    c, q, r = (np.asarray(a, np.float64) for a in (mol.coords, mol.charges, mol.radii))
    qf = forces_ref.qf_force(u, c, q, grid, int(e.chgm[-1]))
    notes = []
    if e.srfm in ("spl2", "spl4"):
        order = int(e.srfm[-1])
        srad = 1.4 if e.srad is None else e.srad   # pbeparm.c:147 默认 1.4
        faces = (full[0][:-1], full[1][:, :-1], full[2][:, :, :-1])
        db = forces_ref.db_force(u, *faces, c, r, grid, order, e.swin, srad, e.pdie, e.sdie, zmagic)
        ib = forces_ref.ib_force(u, access, c, r, grid, order, e.swin, max_ion_radius(e),
                                 zkappa2, zmagic)
    else:  # vpmg.c Vpmg_dbForce/ibForce: 非 spline 表面打印 Skipping, 力记 0
        db = ib = np.zeros_like(qf)
        notes.append(f"calcforce + srfm {e.srfm}: 同 APBS, db/ib 只对 spline 表面计算, 记 0")
    tot = qf + db + ib
    conv = apbs_kT_to_kJmol()
    out = {"force_notes": notes,
           "net_force_kT_A": {k: v.sum(0).tolist() for k, v in
                              (("qf", qf), ("db", db), ("ib", ib), ("tot", tot))}}
    out["net_force_kJ_mol_A"] = {k: [x * conv for x in v] for k, v in out["net_force_kT_A"].items()}
    if e.calcforce == "comps":
        out["force_kT_A"] = {"qf": qf.tolist(), "db": db.tolist(), "ib": ib.tolist(),
                             "tot": tot.tolist()}
    return out


def _solve_npbe(e, prob, sol_lin, grid, rho, coords, q, full, zkappa2, constants, tol, max_iter):
    """npbe (计划 2026-12-04-jaxpbsa-2-0-npbe.md D2): LPBE 解作初值的一般离子 Newton;
    零盐时与 lpbe 相同 (APBS Vpmg_energy: 零盐 total = ½ qf)。"""
    from ..pb.nonlinear_ions import ion_terms, npbe_energy_kT, npbe_newton_ions
    from ..pb.operator import interior_mask
    zmagic = apbs_zmagic() if constants == "apbs" else 4.0 * np.pi * BJERRUM_VAC
    if e.chgm == "spl2" or "charge" in e.usemap:
        qf_of = lambda u: float(jnp.sum(rho * u) * grid.h ** 3)
    else:
        qf_of = lambda u: 2.0 * float(state_energy_kT(u, coords, q, grid))
    if ionic_strength(e) <= 0.0:
        return sol_lin, 0.5 * qf_of(sol_lin.u), {"qf": qf_of(sol_lin.u), "diel": None, "qm": 0.0,
                                                 "total": 0.5 * qf_of(sol_lin.u),
                                                 "newton_iters": 0, "note": "零盐: 与 lpbe 相同"}
    qj, sj = ion_terms([i[0] for i in e.ions], [i[1] for i in e.ions])
    mask = interior_mask(grid)
    u, it, rr, ok, quq = npbe_newton_ions(prob.eps_x, prob.eps_y, prob.eps_z, prob.kbar2, prob.b,
                                          sol_lin.u, mask, grid.h, qj, sj, tol=tol,
                                          inner_tol=1e-3, max_newton=60, max_iter=max_iter,
                                          use_mg=False)
    sol = sol_lin._replace(u=u, relres=rr, converged=sol_lin.converged & ok,
                           iters=sol_lin.iters + 1000 * it)
    comp = npbe_energy_kT(u, qf_of(u), prob.eps_x, prob.eps_y, prob.eps_z, prob.kbar2, grid,
                          zmagic, qj, sj, zkappa2=zkappa2)
    from ..pb.nonlinear import NPB_U_CLIP
    comp.update({"newton_iters": int(it), "newton_converged": bool(ok),
                 "continuation_triggered": comp["max_abs_qu_ion"] > NPB_U_CLIP})
    return sol, comp["total"], comp


def _derived_field(kind, e, mol, grid, sol):
    """write lap/edens/ndens/qdens/smol/sspl/vdw/ivdw (vpmg.c Vpmg_fillArray; 参数同 routines.c:2815-2935)。"""
    from . import derived
    c, r = np.asarray(mol.coords, np.float64), np.asarray(mol.radii, np.float64)
    srad = 1.4 if e.srad is None else e.srad          # pbeparm.c:147
    sdens = 10.0 if e.sdens is None else e.sdens
    irad = max_ion_radius(e)
    if kind == "vdw":
        return derived.vdw_acc(c, r, grid)
    if kind == "ivdw":
        return derived.ivdw_acc(c, r, grid, irad)
    if kind == "smol":
        return derived.mol_acc(c, r, grid, srad, sdens, irad)
    if kind == "sspl":
        return derived.spline_acc(c, r, grid, e.swin)
    u = np.asarray(sol.u, np.float64)
    if kind == "lap":
        return derived.lap_field(u, grid)
    if kind == "edens":
        eps = e.pdie + (e.sdie - e.pdie) * derived.mol_acc(c, r, grid, srad, sdens, irad)
        return derived.edens_field(u, eps, grid)
    nd, qd = derived.ion_density_fields(u, derived.ivdw_acc(c, r, grid, irad), e.ions, e.equation)
    return nd if kind == "ndens" else qd


def _print_outputs(inp, results):
    outputs = []
    conversion = apbs_kT_to_kJmol()
    for p in inp.prints:
        if p.kind == "apolforce":  # printApolForce (routines.c:3948): 原始量按块加减, tot = 三项相加
            off = len(inp.elecs)
            comps = all("apolar_force" in results[off + i] for _, i in p.terms)
            key = "apolar_force" if comps else "apolar_net_force"
            comb = {k: sum(sign * np.asarray(results[off + i][key][k]) for sign, i in p.terms)
                    for k in ("sasa", "sav", "wca")}
            comb["tot"] = comb["wca"] + comb["sav"] + comb["sasa"]
            outputs.append({"kind": p.kind, "line": p.line,
                            ("force_kJ_mol_A" if comps else "net_force_kJ_mol_A"):
                            {k: v.tolist() for k, v in comb.items()},
                            "note": "APBS printApolForce: sasa/sav/wca 为未乘 γ/p 的原始量"})
            continue
        if p.kind == "apolenergy":  # printApolEnergy (routines.c:3322): 结果在 ELEC 之后
            labels = [("+" if sign > 0 and i else "-" if sign < 0 else "")
                      + (inp.apolars[idx].name or str(idx + 1)) for i, (sign, idx) in enumerate(p.terms)]
            off = len(inp.elecs)
            tot = sum(sign * results[off + idx]["energy_kJ_mol"] for sign, idx in p.terms)
            outputs.append({"kind": p.kind, "line": p.line, "expression": " ".join(labels),
                            "energy_kJ_mol": tot})
            continue
        labels = []
        for sign, idx in p.terms:
            e = inp.elecs[idx]
            labels.append(("+" if sign > 0 and labels else "-" if sign < 0 else "")
                          + (e.name or str(idx + 1)))
        if p.kind in ("force", "elecforce"):
            # routines.c printElecForce: 按 ELEC 加减; comps 给逐原子, total 给分子净力
            key = "force_kT_A" if all("force_kT_A" in results[i] for _, i in p.terms) \
                else "net_force_kT_A"
            comb = {}
            for comp in ("qf", "db", "ib", "tot"):
                comb[comp] = sum(sign * np.asarray(results[idx][key][comp]) for sign, idx in p.terms)
            outputs.append({"kind": p.kind, "line": p.line, "expression": " ".join(labels),
                            key: {k: v.tolist() for k, v in comb.items()},
                            key.replace("kT_A", "kJ_mol_A"): {k: (v * conversion).tolist()
                                                             for k, v in comb.items()}})
            continue
        energy = 0.0
        for sign, idx in p.terms:
            energy += sign * results[idx]["energy_kT"]
        outputs.append({"kind": p.kind, "line": p.line,
                        "expression": " ".join(labels),
                        "energy_kT": energy, "energy_kJ_mol": energy * conversion})
    return outputs


def run_input(path, out_dir=None, precision: int = 64, tol: float = 1e-9,
              max_iter: int = 20000, constants: str = "jaxpbsa") -> list:
    if constants not in ("jaxpbsa", "apbs"):
        raise ValueError(f'constants 必须是 "jaxpbsa" 或 "apbs", 得到 {constants!r}')
    path = os.fspath(path)
    base = os.path.dirname(os.path.abspath(path))
    out_dir = out_dir or base
    with open(path) as f:
        inp = parse_apbs_input(f.read(), base_dir=base)
    msgs = unsupported_phase1(inp)
    if msgs:
        raise UnsupportedInput(msgs)
    dt = jnp.float64 if precision == 64 else jnp.float32
    mols, maps, vparam, mol_eps = {}, {}, None, {}
    for r in inp.reads:
        if r.kind == "mol":
            mols[len(mols) + 1] = read_pqr(inp.path(r.paths[0]))
        elif r.kind == "parm":
            from ..formats.vparam import read_vparam_flat
            vparam = read_vparam_flat(inp.path(r.paths[0]))
        else:
            maps.setdefault(r.kind, []).append([read_dx(inp.path(p)) for p in r.paths])
    if vparam is not None:
        # routines.c loadMolecules / valist.c Valist_readPQR: 有参数文件时 PQR 的 q、R、ε 全部按名字
        # 覆盖 (ELEC 同样使用覆盖后的值), 找不到即失败
        from ..formats.vparam import apply_vparam
        for k in list(mols):
            mols[k], mol_eps[k] = apply_vparam(mols[k], vparam)
    results = []
    for e in inp.elecs:
        notes = []
        mol = mols[e.mol]
        consts = _constants(e, constants)
        if e.method == "mg-auto":
            grids = focus_levels(e.cglen, e.fglen, _center(e.cgcent, mols),
                                 _center(e.fgcent, mols), e.dime)
            solutions, levels = [], []
            for i, level_grid in enumerate(grids):
                if i == 0:
                    if e.bcfl not in ("zero", "sdh", "mdh"):
                        raise UnsupportedInput([f"{e.where}: mg-auto 第一层需要 zero/sdh/mdh"])
                    u_bc = _analytic_boundary(e, mol, level_grid, dt, consts[1], lb=consts[2])
                else:
                    u_bc = interpolate_shell(solutions[-1].u, grids[i - 1], level_grid)
                prob, full, access, level_notes = _level_problem(e, mol, level_grid, dt, u_bc, consts)
                sol = solve_state(prob, level_grid, SolveConfig(tol=tol, max_iter=max_iter))
                solutions.append(sol)
                levels.append({"origin": level_grid.origin, "shape": level_grid.shape,
                               "h": level_grid.h, "iters": int(sol.iters),
                               "relres": float(sol.relres), "converged": bool(sol.converged)})
            grid = grids[-1]
            sol = solutions[-1]
            e_kT = float(focus_energy_kT([s.u for s in solutions], grids,
                                         jnp.asarray(mol.coords, dt), jnp.asarray(mol.charges, dt)))
            written = []
            fields = {"charge": _assign_charge(e, jnp.asarray(mol.coords, dt),
                                               jnp.asarray(mol.charges, dt), grid),
                      "pot": sol.u}
            for w in e.writes:
                if w.kind == "atompot":
                    written.append(_write_atompot(w, out_dir, sol.u, jnp.asarray(mol.coords, dt), grid))
                    continue
                fn = os.path.join(out_dir, f"{w.stem}.dx")
                if w.kind in fields:
                    write_dx(fn, np.asarray(fields[w.kind]), grid.origin, (grid.h,) * 3,
                             comment=f"JAXPBSA {w.kind}")
                elif w.kind in ("dielx", "diely", "dielz"):
                    ax = "xyz".index(w.kind[-1]); o = list(grid.origin); o[ax] += grid.h / 2
                    write_dx(fn, np.asarray(full[ax]), tuple(o), (grid.h,) * 3)
                elif w.kind == "kappa":
                    write_dx(fn, access, grid.origin, (grid.h,) * 3)
                written.append(fn)
            results.append({"name": e.name, "grid": {"origin": grid.origin, "shape": grid.shape, "h": grid.h},
                            "levels": levels, "solved": True, "ionic_strength_M": ionic_strength(e),
                            "zkappa2": float(consts[1]), "constants": constants,
                            "iters": int(sum(v["iters"] for v in levels)),
                            # 任何一层没收敛都算未收敛 (粗层的势就是细层的边界)
                            "relres": float(sol.relres), "converged": all(v["converged"] for v in levels),
                            "energy_kT": e_kT, "energy_kcal": e_kT * KT_TO_KCAL,
                            "n_atoms_outside": int(np.sum(~np.asarray(inside_mask(jnp.asarray(mol.coords, dt), grid)))),
                            "written": written, "model_notes": level_notes + ["mg-auto: 粗势插值边界; 能量按原子分区"]})
            continue
        grid = _grid(e, mols)
        coords = jnp.asarray(mol.coords, dt)
        q = jnp.asarray(mol.charges, dt)
        radii = jnp.asarray(mol.radii, dt)
        if "charge" in e.usemap:
            rho = jnp.asarray(rho_from_apbs(maps["charge"][e.usemap["charge"] - 1][0], grid), dt)
            notes.append("电荷密度来自 usemap charge")
        else:
            rho = _assign_charge(e, coords, q, grid)
        if "diel" in e.usemap:
            dmaps = maps["diel"][e.usemap["diel"] - 1]
            faces_from_apbs(*dmaps, grid)  # 只做网格/半格偏移检查
            full = tuple(m.data for m in dmaps)
            notes.append("面介电来自 usemap diel")
        else:
            full, access, note = _faces_and_access(e, mol, grid)
            notes.append(note)
        ex, ey, ez = (jnp.asarray(a, dt) for a in (full[0][:-1], full[1][:, :-1], full[2][:, :, :-1]))
        # 线性盐 (Task 3.4): κ̄² = zkappa2 × 离子可及度, zkappa2 = ε_w·κ² 为常数 (vpmg.c:450-466, vpbe.c:432-447)
        ion_I = ionic_strength(e)
        src_scale, zkappa2, lb = consts
        if "diel" in e.usemap:  # 面图来自外部时, 离子可及度仍按 srfm 从分子构造
            access = (_faces_and_access(e, mol, grid)[1] if e.srfm in ("spl2", "spl4")
                      else ion_access_apbs(mol.coords, mol.radii, grid, max_ion_radius(e),
                                           ionic_strength(e)))
        kbar2 = jnp.asarray(zkappa2 * access, dt)
        u_bc = None
        if e.bcfl in ("sdh", "mdh"):  # Task 3.5: APBS 远场边界 (pb/boundary.py); zero 时壳层为 0
            pts, flat = shell_indices(grid)
            kappa = float(np.sqrt(zkappa2 / e.sdie)) if zkappa2 > 0 else 0.0
            args = (jnp.asarray(pts, dt), coords, q, radii)
            ub = (sdh_boundary_values(*args, e.pdie, e.sdie, kappa, lb=lb) if e.bcfl == "sdh"
                  else mdh_boundary_values(*args, e.sdie, kappa, lb=lb))
            u_bc = jnp.zeros(grid.shape, dt).reshape(-1).at[flat].set(ub).reshape(grid.shape)
        prob = problem_from_maps(grid, rho, ex, ey, ez, kbar2=kbar2, u_bc=u_bc)
        if src_scale != 1.0:
            prob = prob._replace(b=prob.b * src_scale)
        if e.bcfl == "map":
            from ..apbs.maps import grid_from_dx
            source = maps["pot"][e.usemap["pot"] - 1][0]
            coarse_grid = grid_from_dx(source)
            prob = prob._replace(u_bc=interpolate_shell(jnp.asarray(source.data, dt), coarse_grid, grid))
            notes.append("bcfl map: 外部电势图三线性插值到壳层")
        solved = e.method != "mg-dummy"  # mg-dummy: 只构图, 不调用求解器
        sol = solve_state(prob, grid, SolveConfig(tol=tol, max_iter=max_iter)) if solved else None
        if solved and (e.chgm == "spl2" or "charge" in e.usemap):
            e_kT = float(state_energy_volume_kT(sol.u, rho, grid))
        else:
            e_kT = float(state_energy_kT(sol.u, coords, q, grid)) if solved else None
        npbe_rep = None
        if solved and e.equation == "npbe":
            sol, e_kT, npbe_rep = _solve_npbe(e, prob, sol, grid, rho, coords, q, full, zkappa2,
                                              constants, tol, max_iter)
            notes.append("npbe: 一般离子 Boltzmann 项 (pb/nonlinear_ions.py), LPBE 解作初值; "
                         "能量按 APBS Vpmg_energy (有盐 qf − diel − qm)")
        written = []
        fields = {"charge": rho, **({"pot": sol.u} if solved else {})}
        for w in e.writes:
            if w.kind == "atompot":
                written.append(_write_atompot(w, out_dir, sol.u, coords, grid))
                continue
            fn = os.path.join(out_dir, f"{w.stem}.dx")
            if w.kind in fields:
                write_dx(fn, np.asarray(fields[w.kind]), grid.origin, (grid.h,) * 3,
                         comment=f"JAXPBSA {w.kind}")
            elif w.kind in ("dielx", "diely", "dielz"):
                ax = "xyz".index(w.kind[-1])
                o = list(grid.origin); o[ax] += grid.h / 2
                write_dx(fn, np.asarray(full[ax]), tuple(o), (grid.h,) * 3,
                         comment=f"JAXPBSA {w.kind} (APBS 布局, 半格偏移)")
            elif w.kind == "kappa":
                write_dx(fn, access, grid.origin, (grid.h,) * 3,
                         comment="JAXPBSA kappa: 离子可及度 (APBS write kappa 同义)")
            else:  # Phase 4.4 派生场与可及度图 (apbs/derived.py)
                write_dx(fn, _derived_field(w.kind, e, mol, grid, sol), grid.origin,
                         (grid.h,) * 3, comment=f"JAXPBSA {w.kind} (APBS Vpmg_fillArray 同义)")
            written.append(fn)
        result = {
            "name": e.name, "grid": {"origin": grid.origin, "shape": grid.shape, "h": grid.h},
            "solved": solved, "ionic_strength_M": ion_I, "zkappa2": zkappa2, "constants": constants,
            "iters": int(sol.iters) if solved else None,
            "relres": float(sol.relres) if solved else None,
            "converged": bool(sol.converged) if solved else None,
            "energy_kT": e_kT, "energy_kcal": e_kT * KT_TO_KCAL if solved else None,
            "n_atoms_outside": int(np.sum(~np.asarray(inside_mask(coords, grid)))),
            "written": written, "model_notes": notes,
        }
        if npbe_rep is not None:
            result["npbe"] = npbe_rep
        if solved:
            result.update(_component_outputs(e, sol, coords, q, rho, full, grid, constants,
                                             kbar2=prob.kbar2))
            result.update(_force_outputs(e, sol, mol, full, access, grid, constants, zkappa2))
        results.append(result)
    # APOLAR 块 (计划 2026-12-04-jaxpbsa-2-0-apolar.md): 结果接在 ELEC 结果之后
    from .apolar import apolar_energy, apolar_forces
    for a in inp.apolars:
        mol = mols[a.mol]
        wat = None
        if vparam is not None:  # initAPOL: WAT OW, 否则 WAT O
            w = vparam.get("WAT", "OW") or vparam.get("WAT", "O")
            if w is None and abs(a.bconc) > 1e-9:
                raise UnsupportedInput([f"{a.where}: 参数文件里没有 WAT OW / WAT O"])
            wat = (w.radius, w.epsilon) if w is not None else None
        res = apolar_energy(a, mol.coords, mol.radii, mol_eps.get(a.mol), wat)
        if a.calcforce != "no":  # forceAPOL: 原始量 (未乘 γ/p), 见 apolar.apolar_forces
            f = apolar_forces(a, mol.coords, mol.radii, mol_eps.get(a.mol), wat)
            res["apolar_net_force"] = {k: np.asarray(f[k]).sum(0).tolist() for k in ("sasa", "sav", "wca")}
            if a.calcforce == "comps":
                res["apolar_force"] = f
        results.append({"name": a.name, "apolar": True, "calcenergy": a.calcenergy, **res,
                        "model_notes": ["APOLAR: γ·SASA + p·SAV + WCA (routines.c energyAPOL), kJ/mol"]
                        + (["calcenergy comps: APBS 只打印“不能算分量”, 这里照样给出各项"]
                           if a.calcenergy == "comps" else [])})
    if results:
        results[-1]["prints"] = _print_outputs(inp, results)
    return results
