"""可微平滑 SASA（第二阶段 2.4，2026-12-16；公式来自 experiments/2026-12-12_cln025_pbsa/pbsa_cv.py 的 smooth_area）。

库里另两套 SA 都不光滑：``sa/jax_sr.py`` 是硬遮挡计数，``apbs/apolar.py`` 的 dSASA 在硬计数上做有限差分。
采样点 p_ik = x_i + R_i u_k（R_i = r_i + 探针半径，u = golden_spiral(P)，与 jax_sr 同一套点）；
j 对 p 的遮挡 b_jk = σ((R_j² − |p − x_j|²) / (2 R_j w))，w → 0 时即 jax_sr 的硬判据 |p − x_j|² < R_j²；
暴露 e_ik = Π_{j≠i}(1 − b_jk)（log 空间求和），A_i = 4π R_i² / P · Σ_k e_ik。
CLN025 实测（pbsa_cv.py areas）：w = 0.1 Å 时对硬 SR 平均 −4%（Pearson 0.985–0.998），w = 0.05 Å 时 −1.1%。

按原子逐个计算（``lax.map``），内存 O(P·N)，不再分配 [N, P, N]；每个原子内的求和顺序与原写法相同。
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from ..constants import PROBE_RADIUS
from .jax_sr import golden_spiral


def _atom_area(i, x, R, u, w, mask):
    p = x[i] + R[i] * u                                                    # [P,3]
    d2 = jnp.sum((p[:, None, :] - x[None, :, :]) ** 2, axis=-1)           # [P,N]
    arg = (R[None, :] ** 2 - d2) / (2.0 * R[None, :] * w)
    logfree = jax.nn.log_sigmoid(-arg)
    skip = (jnp.arange(x.shape[0]) == i) | ~mask                          # 自身与 padding 不遮挡
    logfree = jnp.where(skip[None, :], 0.0, logfree)
    e = jnp.exp(jnp.sum(logfree, axis=-1))                                 # [P]
    return 4.0 * jnp.pi * R[i] ** 2 / u.shape[0] * jnp.sum(e)


def smooth_sasa(coords, radii, probe_radius: float = PROBE_RADIUS, n_points: int = 960, w: float = 0.1,
                per_atom: bool = False, atom_mask=None):
    """coords [N,3] Å，radii [N] Å → 总面积 Å²（``per_atom=True`` 时 [N]）。可 jax.grad / jit。
    ``atom_mask``（可选，False = padding）：padding 原子不遮挡、面积记 0。"""
    x = jnp.asarray(coords)
    dt = x.dtype
    R = jnp.asarray(radii, dt) + jnp.asarray(probe_radius, dt)
    mask = jnp.ones(x.shape[0], bool) if atom_mask is None else jnp.asarray(atom_mask, bool)
    u = jnp.asarray(golden_spiral(n_points), dt)
    wv = jnp.asarray(w, dt)
    a = jax.lax.map(jax.checkpoint(lambda i: _atom_area(i, x, R, u, wv, mask)), jnp.arange(x.shape[0]))
    a = jnp.where(mask, a, 0.0)
    return a if per_atom else jnp.sum(a)
