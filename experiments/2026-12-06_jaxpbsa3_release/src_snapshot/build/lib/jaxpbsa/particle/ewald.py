"""3.0 M10 §2：周期 Ewald 参考（稠密显式求和，只用于小体系）。

E = E_real + E_recip + E_self + E_background + E_surface + E_excl（均已乘 k/eps，kcal/mol）：
- E_real = ½ Σ_{i,j} Σ′_n k q_i q_j erfc(α|r_ij+n|)/|r_ij+n|，n 显式枚举 [−n_images, n_images]³；
- E_recip = k/(2πV) Σ_{m≠0} exp(−π²|m̃|²/α²)/|m̃|² |S(m)|²，m̃ = box⁻¹ m，S(m) = Σ q_j exp(2πi m̃·r_j)；
- E_self = −k α/√π Σ q²；
- E_background = −k π Q²/(2Vα²)：净电荷 Q ≠ 0 时的均匀中和背景约定（不是唯一的有限尺寸修正，总稿 §8.1）；
- E_surface：surface_eps=None 为 tin-foil（0）；否则 2πk/((2ε′+1)V)|Σ q_i r_i|²，依赖未折叠坐标；
- E_excl = −k Σ (1 − s) q_i q_j / r_ij（最小像），见 `cell.Exclusions`。
"""
from __future__ import annotations

import itertools
import math

import jax.numpy as jnp
import numpy as np
from jax.scipy.special import erfc

from ..constants import COULOMB_K
from .cell import Exclusions, exclusion_correction, volume


def _int_grid(n):
    r = range(-n, n + 1)
    return np.array(list(itertools.product(r, r, r)), dtype=float)


def common_terms(coords, q, box, alpha, exclusions, surface_eps):
    """自能、中和背景、表面项、排除修正（未乘 k/eps）；Ewald 参考与 PME 共用。"""
    v = volume(box)
    e_self = -alpha / math.sqrt(math.pi) * jnp.sum(q * q)
    qt = jnp.sum(q)
    e_bg = -jnp.pi * qt ** 2 / (2 * v * alpha ** 2)
    if surface_eps is None:
        e_surf = jnp.zeros((), coords.dtype)
    else:
        mu = q @ coords
        e_surf = 2 * jnp.pi / ((2 * surface_eps + 1) * v) * jnp.dot(mu, mu)
    return e_self, e_bg, e_surf, exclusion_correction(coords, q, exclusions, box)


def ewald_reference(coords, q, box, alpha, n_images, k_max, exclusions: Exclusions | None = None,
                    eps: float = 1.0, surface_eps: float | None = None):
    coords, box = jnp.asarray(coords), jnp.asarray(box)
    q = jnp.asarray(q, coords.dtype)
    kc = COULOMB_K / eps
    v = volume(box)

    # 实空间
    shifts = jnp.asarray(_int_grid(n_images)) @ box  # [S,3]
    is_zero = jnp.asarray(np.all(_int_grid(n_images) == 0, axis=1))
    n = coords.shape[0]
    d = coords[None, :, None, :] - coords[:, None, None, :] + shifts[None, None, :, :]  # [N,N,S,3]
    r2 = jnp.sum(d * d, -1)
    self_pair = ((jnp.eye(n, dtype=bool)[:, :, None]) & is_zero[None, None, :]) | (r2 == 0)  # 含重合位点
    r = jnp.sqrt(jnp.where(self_pair, 1.0, r2))
    e_real = 0.5 * jnp.sum(jnp.where(self_pair, 0.0, q[:, None, None] * q[None, :, None] * erfc(alpha * r) / r))

    # 倒空间
    m = _int_grid(k_max)
    m = jnp.asarray(m[np.any(m != 0, axis=1)])
    mt = m @ jnp.linalg.inv(box).T  # m̃ = box⁻¹ m（行向量写法）
    m2 = jnp.sum(mt * mt, -1)
    phase = 2 * jnp.pi * (coords @ mt.T)  # [N,M]
    s_re, s_im = q @ jnp.cos(phase), q @ jnp.sin(phase)
    e_recip = jnp.sum(jnp.exp(-(jnp.pi ** 2) * m2 / alpha ** 2) / m2 * (s_re ** 2 + s_im ** 2)) / (2 * jnp.pi * v)

    e_self, e_bg, e_surf, e_excl = common_terms(coords, q, box, alpha, exclusions, surface_eps)
    terms = {"real": e_real, "recip": e_recip, "self": e_self, "background": e_bg,
             "surface": e_surf, "exclusion": e_excl}
    out = {k: kc * x for k, x in terms.items()}
    out["energy"] = sum(out[k] for k in terms)
    return out
