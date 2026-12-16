"""三态（复合物 C / 受体 R / 配体 L）结合静电能（第二阶段 2.3，2026-12-16）。

ΔG_elec = ΔE_Coul + ΔU_RF：
- ΔU_RF = U_C − U_R − U_L，各态 U = ΔJ* − ΔW_out（``Engine.energy_and_forces``，两态反应场）；
- ΔE_Coul = R–L 原子对在 ε_in 中的库仑能（MM/PBSA 约定，同 experiments/2026-12-13_inverse_design/run_bd.py）。

网格策略 ``grid_policy``：
- ``"shared_cr"``：C、R 用 Engine 的网格，L 用 ``ligand_grid``（论文 Table 8 / run_bd.py 的写法）；
- ``"shared_all"``：三态都用 Engine 的网格；
- ``"independent"``：C 用 Engine 的网格，R 用 ``receptor_grid``，L 用 ``ligand_grid``。
同一网格上 C 与 R/L 的网格误差部分相消；策略改变时能量会变（差异量级见 Table 8 的网格复核，
experiments/2026-12-16_table8_grid/README.md），多放置评价用 ``placement_report``。
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ..constants import COULOMB_K
from .result import NONFINITE, outputs_finite
from .system import System
from .units import KCAL_TO_KJ

POLICIES = ("shared_cr", "shared_all", "independent")
_KE = COULOMB_K * KCAL_TO_KJ / 10.0          # kcal·Å/(mol·e²) → kJ·nm/(mol·e²)


def _subset(system: System, idx) -> System:
    return System(system.positions[..., idx, :], system.charges[..., idx], system.radii[..., idx],
                  system.atom_mask[..., idx])


def _coulomb(pos, q, mask, rec, lig, eps_in):
    pr, pl = pos[rec], pos[lig]
    qr, ql = jnp.where(mask[rec], q[rec], 0.0), jnp.where(mask[lig], q[lig], 0.0)
    d = jnp.linalg.norm(pl[:, None, :] - pr[None, :, :], axis=-1)
    valid = mask[lig][:, None] & mask[rec][None, :]
    d = jnp.where(valid, d, 1.0)
    return _KE / eps_in * jnp.sum(jnp.where(valid, ql[:, None] * qr[None, :] / d, 0.0))


def engines_for(eng, grid_policy, ligand_grid, receptor_grid):
    if grid_policy not in POLICIES:
        raise ValueError(f"grid_policy 必须是 {POLICIES} 之一，得到 {grid_policy!r}")
    if grid_policy == "shared_all":
        return eng, eng
    if ligand_grid is None:
        raise ValueError(f'grid_policy="{grid_policy}" 需要 ligand_grid')
    if grid_policy == "shared_cr":
        return eng, eng._sub_engine(ligand_grid)
    if receptor_grid is None:
        raise ValueError('grid_policy="independent" 需要 receptor_grid 与 ligand_grid')
    return eng._sub_engine(receptor_grid), eng._sub_engine(ligand_grid)


def binding_energy(eng, system: System, receptor, ligand, grid_policy="shared_cr", ligand_grid=None,
                   receptor_grid=None) -> dict:
    rec, lig = np.asarray(receptor, np.int64), np.asarray(ligand, np.int64)
    er, el = engines_for(eng, grid_policy, ligand_grid, receptor_grid)
    oc = eng.energy_and_forces(system)
    orr = er.energy_and_forces(_subset(system, rec))
    ol = el.energy_and_forces(_subset(system, lig))
    du = oc["energy"] - orr["energy"] - ol["energy"]
    ec, (gx, gq) = jax.value_and_grad(_coulomb, argnums=(0, 1))(
        system.positions, system.charges, system.atom_mask, rec, lig, eng.model.eps_in)
    m = system.atom_mask
    gx = jnp.where(m[:, None], gx, 0.0)
    gq = jnp.where(m, gq, 0.0)
    forces = oc["forces"].at[rec].add(-orr["forces"]).at[lig].add(-ol["forces"]) - gx
    dq = oc["dE_dcharges"].at[rec].add(-orr["dE_dcharges"]).at[lig].add(-ol["dE_dcharges"]) + gq
    dr = oc["dE_dradii"].at[rec].add(-orr["dE_dradii"]).at[lig].add(-ol["dE_dradii"])
    out_ok = outputs_finite(ec, forces, dq, dr)
    states = (oc, orr, ol)
    fst = jnp.asarray(0, jnp.int32)
    fstage = jnp.asarray(0, jnp.int32)
    fstate = jnp.asarray(0, jnp.int32)
    for k, o in reversed(list(enumerate(states, start=1))):       # 第一个失败的态：C → R → L
        bad = o["failure_status"] != 0
        fst, fstage, fstate = (jnp.where(bad, o["failure_status"], fst), jnp.where(bad, o["failure_stage"], fstage),
                               jnp.where(bad, k, fstate))
    from .result import STAGE_OUTPUT
    nofail = fst == 0
    fst = jnp.where(nofail & ~out_ok, NONFINITE, fst)
    fstage = jnp.where(nofail & ~out_ok, STAGE_OUTPUT, fstage)
    valid = oc["valid"] & orr["valid"] & ol["valid"] & out_ok
    return {"delta_elec": ec + du, "delta_coulomb": ec, "delta_reaction_field": du,
            "energy_complex": oc["energy"], "energy_receptor": orr["energy"], "energy_ligand": ol["energy"],
            "forces": forces, "dE_dcharges": dq, "dE_dradii": dr,
            "status_complex": oc["status"], "status_receptor": orr["status"], "status_ligand": ol["status"],
            "valid": valid, "grad_valid": valid, "failure_status": fst, "failure_stage": fstage,
            "failure_state": fstate, "grid_policy": grid_policy}


def placement_report(eng, system: System, receptor, ligand, offsets_nm, **kw) -> dict:
    """整体刚体平移 K 个偏移（nm）后的结合静电能：物理上不变，偏移间的差全部来自网格放置。"""
    offs = np.asarray(offsets_nm, float).reshape(-1, 3)
    rows = [binding_energy(eng, system.replace(positions=system.positions + jnp.asarray(o, system.positions.dtype)),
                           receptor, ligand, **kw) for o in offs]
    de = jnp.stack([r["delta_elec"] for r in rows])
    drf = jnp.stack([r["delta_reaction_field"] for r in rows])
    ok = jnp.stack([r["valid"] for r in rows])
    return {"delta_elec": de, "delta_reaction_field": drf, "valid_each": ok, "offsets_nm": offs,
            "mean": jnp.mean(de), "std": jnp.std(de), "all_valid": jnp.all(ok)}
