"""APBS 3.4.1 的单位常数 (2026-12-02 审查修复第 5/6 条)。

APBS 内部有两套常数:
  * 源项 zmagic 与盐项 zkappa2 用 cgs 常数 (快照 src/generic/vpbe.c:315-318):
    N_A = 6.022045e23, e_c = 4.803242384e-10 esu, k_B = 1.380662e-16 erg/K;
  * sdh / mdh 边界用 SI 常数 (generic/vunit.h), 见 pb.boundary.apbs_lb()。
两者之比 0.99998797。JAXPBSA 自己的常数 (constants.py) 不动 (用户 2026-12-02 "先保持现状");
这里的函数只在 `run_input(..., constants="apbs")` 与对拍时使用。

已复现 3.4.1 日志: zmagic 7042.98, zkappa2(0.15 M) 1.27239。
"""
from __future__ import annotations

import math

from ..constants import BJERRUM_VAC
from ..pb.boundary import apbs_lb  # noqa: F401  (SI 常数的 Bjerrum 长度, 边界用)

_NA = 6.022045000e23
_EC = 4.803242384e-10
_KB = 1.380662000e-16
_T = 298.15


def apbs_zmagic(T: float = _T) -> float:
    """vpbe.c:448: zmagic = (4π e_c²/(k_B T))·1e8, 即 4π × 真空 Bjerrum 长度 (Å)。"""
    return (4.0 * math.pi * _EC * _EC / (_KB * T)) * 1.0e8


def apbs_zkappa2(ionic_strength_M: float, eps_w: float, T: float = _T) -> float:
    """vpbe.c:438-443: zkappa2 = ε_w·κ², κ² = I·1e-16·8π N_A e_c²/(1000 ε_w k_B T) (Å⁻²)。"""
    if ionic_strength_M == 0.0:
        return 0.0
    xkappa2 = ionic_strength_M * 1.0e-16 * (8.0 * math.pi * _NA * _EC * _EC) / (1000.0 * eps_w * _KB * T)
    return eps_w * xkappa2


def apbs_source_scale() -> float:
    """APBS 源项 / JAXPBSA 源项 = zmagic / (4π·BJERRUM_VAC) ≈ 0.9995030。"""
    return apbs_zmagic() / (4.0 * math.pi * BJERRUM_VAC)


def apbs_kT_to_kJmol(T: float = _T) -> float:
    """APBS 日志换算: Vunit_kb (SI) * 1e-3 * Vunit_Na * T。

    注意日志使用 vunit.h 的 SI 常数, 与 vpbe.c 源项使用的 cgs 常数不同。
    """
    return 1.3806581e-23 * 1.0e-3 * 6.0221367e23 * T
