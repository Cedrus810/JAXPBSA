"""3.0 M13a：已给样本上的热力学积分统计（总稿 §12）。只处理输入样本，不冒充完整自由能。

正则系综、测度不依赖 λ 时：
    dF/dλ   = ⟨∂_λ U⟩
    d²F/dλ² = ⟨∂²_λ U⟩ − β Var(∂_λ U)
    多维热力学度量 g_ij = β² Cov(∂_i U, ∂_j U)
β = 1/kT（与 U 同单位；kcal/mol 时 kT 用 ``constants.KT_TO_KCAL``）。方差用总体方差（ddof=0），
与上式的定义一致；样本有限时的偏差与相关时间由调用者处理。
"""
from __future__ import annotations

import numpy as np


def dF_dlambda(du):
    return float(np.mean(np.asarray(du, float)))


def d2F_dlambda2(du, d2u, beta):
    du, d2u = np.asarray(du, float), np.asarray(d2u, float)
    return float(np.mean(d2u) - beta * np.var(du))


def thermodynamic_metric(dU, beta):
    """dU: [S, P]（样本 × 参数）→ β² Cov，[P, P]。"""
    d = np.asarray(dU, float)
    d = d - d.mean(axis=0, keepdims=True)
    return beta ** 2 * (d.T @ d) / d.shape[0]
