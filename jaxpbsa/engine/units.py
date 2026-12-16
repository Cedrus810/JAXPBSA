"""3.0 公开单位与内部单位的换算（细化稿 §8 D1/D2，用户 2026-12-04 同意）。

公开：nm、e、kJ/mol。内部：Å、e、kT/e（电势）、kcal/mol（能量）。
kT 沿用 2.0 的 ``KT_TO_KCAL``（对应 298.00 K，用户 2026-12-02 "先保持现状"），
3.0 与 2.0 的能量数字因此一致。
"""
from __future__ import annotations

from ..constants import KJ_TO_KCAL, KT_TO_KCAL, NM_TO_ANGSTROM

KCAL_TO_KJ = 1.0 / KJ_TO_KCAL
KT_TO_KJ = KT_TO_KCAL * KCAL_TO_KJ


def nm_to_angstrom(x):
    return x * NM_TO_ANGSTROM


def angstrom_to_nm(x):
    return x / NM_TO_ANGSTROM


def kt_to_kj_mol(e):
    return e * KT_TO_KJ


def kcal_to_kj_mol(e):
    return e * KCAL_TO_KJ


def force_kcal_A_to_kj_nm(f):
    """kcal/mol/Å → kJ/mol/nm。"""
    return f * KCAL_TO_KJ * NM_TO_ANGSTROM


# 公开方法输出键的单位（第二阶段 T1.2，2026-12-16）。"1" = 无量纲，"bool" = 标志，"status" = 状态码
# （jaxpbsa.engine.result.STATUS_NAMES），"stage" = 失败阶段码（STAGE_NAMES），"count" = 迭代次数；
# "obs" 为用户观测量的单位。伴随右端范数是内部离散残差（kT/e 电势的 PB 残差，内部网格单位）。
OUTPUT_UNITS = {
    # 能量与导数
    "energy": "kJ/mol", "forces": "kJ/mol/nm", "dE_dcharges": "kJ/mol/e", "dE_dradii": "kJ/mol/nm",
    "dE_deps_in": "kJ/mol", "dE_deps_out": "kJ/mol", "dE_dsalt_molar": "kJ/mol/M", "dE_dtemperature": "kJ/mol/K",
    "dE_dswin_nm": "kJ/mol/nm", "dE_dion_radius_nm": "kJ/mol/nm", "dE_dion_conc_molar": "kJ/mol/M",
    "adjoint_correction": "kJ/mol/nm", "hvp": "kJ/mol/nm^2",
    "value": "obs", "grad_positions": "obs/nm",
    # 状态与有效性
    "valid": "bool", "grad_valid": "bool", "output_finite": "bool", "adjoint_valid": "bool", "forward_valid": "bool",
    "failure_status": "status", "failure_stage": "stage", "status": "status",
    "status_solvent": "status", "status_ref": "status", "forward_status": "status",
    "forward_status_solvent": "status", "forward_status_ref": "status",
    "adjoint_status": "status", "adjoint_status_solvent": "status", "adjoint_status_ref": "status",
    # 求解诊断
    "relative_residual": "1", "iterations": "count", "adjoint_relative_residual": "1", "adjoint_iterations": "count",
    "adjoint_relres_solvent": "1", "adjoint_relres_ref": "1",
    "adjoint_iterations_solvent": "count", "adjoint_iterations_ref": "count",
    "adjoint_rhs_norm_solvent": "internal residual norm", "adjoint_rhs_norm_ref": "internal residual norm",
    "tangent_relres_solvent": "1", "tangent_relres_ref": "1",
    # finite_size（第二阶段 2.5）
    "raw_energy": "kJ/mol", "correction": "kJ/mol", "corrected_energy": "kJ/mol", "dcorrection_dcharges": "kJ/mol/e",
    "dcorrection_dbox": "kJ/mol/nm", "box_nm": "nm", "net_charge": "e", "applicable": "bool", "method": "text",
    # pbsa（第二阶段 2.4）
    "energy_pb": "kJ/mol", "forces_pb": "kJ/mol/nm", "energy_sa": "kJ/mol", "forces_sa": "kJ/mol/nm",
    "area_nm2": "nm^2", "gamma_kj_mol_nm2": "kJ/mol/nm^2", "beta_kj_mol": "kJ/mol",
    # binding（第二阶段 2.3）
    "delta_elec": "kJ/mol", "delta_coulomb": "kJ/mol", "delta_reaction_field": "kJ/mol",
    "energy_complex": "kJ/mol", "energy_receptor": "kJ/mol", "energy_ligand": "kJ/mol",
    "status_complex": "status", "status_receptor": "status", "status_ligand": "status",
    "failure_state": "state (0 none, 1 complex, 2 receptor, 3 ligand)", "grid_policy": "text",
    "valid_each": "bool", "offsets_nm": "nm", "mean": "kJ/mol", "std": "kJ/mol", "all_valid": "bool",
    # focus（第二阶段 2.2）
    "n_inside": "count", "n_fine_atoms": "count", "energy_definition": "text",
    **{f"{p}_{k}": u for k in ("coarse_solvent", "fine_solvent", "coarse_ref", "fine_ref")
       for p, u in (("status", "status"), ("relres", "1"), ("iterations", "count"))},
}
