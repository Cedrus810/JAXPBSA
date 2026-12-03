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


def _level_problem(e, mol, grid, dt, u_bc=None, consts=None):
    coords = jnp.asarray(mol.coords, dt)
    q = jnp.asarray(mol.charges, dt)
    rho = _assign_charge(e, coords, q, grid)
    srad = 1.4 if e.srad is None else e.srad
    sdens = 10.0 if e.sdens is None else e.sdens
    full = mol_faces_apbs(mol.coords, mol.radii, grid, e.pdie, e.sdie, srad, sdens,
                          max_ion_radius(e))
    if e.srfm == "smol":
        full = smol_smooth(*full)
    ex, ey, ez = (jnp.asarray(a, dt) for a in
                  (full[0][:-1], full[1][:, :-1], full[2][:, :, :-1]))
    ion_I = ionic_strength(e)
    src_scale, zkappa2, _ = consts if consts is not None else _constants(e, "jaxpbsa")
    access = ion_access_apbs(mol.coords, mol.radii, grid, max_ion_radius(e), ion_I)
    prob = problem_from_maps(grid, rho, ex, ey, ez,
                             kbar2=jnp.asarray(zkappa2 * access, dt), u_bc=u_bc)
    if src_scale != 1.0:
        prob = prob._replace(b=prob.b * src_scale)
    notes = [f"srfm {e.srfm}: APBS 一致的面介电 (探针 {srad} Å, sdens {sdens})"]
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


def _print_outputs(inp, results):
    outputs = []
    conversion = apbs_kT_to_kJmol()
    for p in inp.prints:
        energy = 0.0
        labels = []
        for sign, idx in p.terms:
            energy += sign * results[idx]["energy_kT"]
            e = inp.elecs[idx]
            labels.append(("+" if sign > 0 and labels else "-" if sign < 0 else "")
                          + (e.name or str(idx + 1)))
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
    mols, maps = {}, {}
    for r in inp.reads:
        if r.kind == "mol":
            mols[len(mols) + 1] = read_pqr(inp.path(r.paths[0]))
        else:
            maps.setdefault(r.kind, []).append([read_dx(inp.path(p)) for p in r.paths])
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
            srad = 1.4 if e.srad is None else e.srad
            sdens = 10.0 if e.sdens is None else e.sdens  # APBS 默认 sdens 10
            irad = max_ion_radius(e)
            full = mol_faces_apbs(mol.coords, mol.radii, grid, e.pdie, e.sdie, srad, sdens, irad)
            if e.srfm == "smol":  # vpmg.c fillcoCoefMolDiel: 先 mol, 再九点调和平滑
                full = smol_smooth(*full)
            notes.append(f"srfm {e.srfm}: APBS 一致的面介电 (探针 {srad} Å, sdens {sdens})")
        ex, ey, ez = (jnp.asarray(a, dt) for a in (full[0][:-1], full[1][:, :-1], full[2][:, :, :-1]))
        # 线性盐 (Task 3.4): κ̄² = zkappa2 × 离子可及度, zkappa2 = ε_w·κ² 为常数 (vpmg.c:450-466, vpbe.c:432-447)
        ion_I = ionic_strength(e)
        src_scale, zkappa2, lb = consts
        access = ion_access_apbs(mol.coords, mol.radii, grid, max_ion_radius(e), ion_I)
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
        if solved:
            result.update(_component_outputs(e, sol, coords, q, rho, full, grid, constants,
                                             kbar2=prob.kbar2))
        results.append(result)
    if results:
        results[-1]["prints"] = _print_outputs(inp, results)
    return results
