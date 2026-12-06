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
