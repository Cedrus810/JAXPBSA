"""周期带电体系的有限尺寸修正（第二阶段 2.5，2026-12-16；用户采纳："周期带电 O(1/L) 修正：做，作为独立可微修正模块，默认关闭"）。

FS1（本文件）：立方盒、无盐、均匀中和背景。点电荷 Q 在边长 L、介电 ε 的均匀介质中，带均匀中和背景的周期体系与孤立体系的
能量差为 k_e ξ Q²/(2εL)，ξ = −2.837297479（简单立方晶格的 Ewald/Wigner 常数；Hummer, Pratt & García,
J. Phys. Chem. 100, 1206 (1996) 与 physics/9709042 的有限尺寸分析）。两态反应场能 U = J*(溶剂) − J*(参考 ε_in) 的领先项：
    U_per − U_iso ≈ k_e ξ Q²/(2L) · (1/ε_out − 1/ε_in)
修正 = −该项（加到原始周期能量上）。只修 O(1/L)；溶质空腔带来的 O(1/L³) 项不修
（experiments/2026-12-16_phase2/probe_fs1.py：h 0.05 nm、a 0.2 nm 单离子，L 1.2 → 3.2 nm 修正后残差 −5.3 → −0.2 kJ/mol）。
FS2（正交 / 三斜晶胞的晶格 Green 函数）、FS3（非均匀介电、盐屏蔽的数值修正）未做。
"""
from __future__ import annotations

from ..constants import COULOMB_K

WIGNER_SC = -2.837297479480620      # 简单立方 Ewald 常数 ξ_EW


def fs1_applicable(model, shape) -> tuple[bool, str]:
    if model.boundary != "periodic":
        return False, "FS1 只用于 boundary='periodic'"
    if model.electrolyte is not None:
        return False, "FS1 只用于无盐体系（盐屏蔽的有限尺寸项属 FS3）"
    if model.effective_background != "uniform":
        return False, "FS1 需要均匀中和背景（background='uniform' 或 'auto'）"
    if len(set(int(n) for n in shape)) != 1:
        return False, "FS1 只用于立方盒（各轴节点数相同；正交 / 三斜属 FS2）"
    return True, ""


def cubic_madelung_correction(Q, L, eps_in, eps_out, ke=COULOMB_K):
    """修正（与 ke 同单位：ke 为 kcal·Å/mol/e²、L 为 Å 时得 kcal/mol）。对 Q、L 可微。"""
    return -ke * WIGNER_SC * Q * Q / (2.0 * L) * (1.0 / eps_out - 1.0 / eps_in)
