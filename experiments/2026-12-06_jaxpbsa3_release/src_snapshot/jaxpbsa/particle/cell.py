"""3.0 M10：晶胞与排除对的公共工具（计划 docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-m10.md §0）。

约定：box [3,3] 行向量为晶格矢量 a1, a2, a3（可三斜），分数坐标 s = r · box⁻¹。单位 Å、e、kcal/mol。
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np


def volume(box):
    return jnp.abs(jnp.linalg.det(box))


def reciprocal(box):
    """倒格矢（不含 2π），行向量 b_i，满足 a_i · b_j = δ_ij。"""
    return jnp.linalg.inv(box).T


def perpendicular_widths(box):
    """三个方向的垂直宽度 w_i = 1/|b_i|。"""
    return 1.0 / jnp.linalg.norm(reciprocal(box), axis=1)


def min_image(d, box):
    """位移 d [...,3] 的最小像（分数坐标取整）。r ≤ min(w)/2 的像唯一且等于此结果。"""
    s = d @ jnp.linalg.inv(box)
    return (s - jnp.round(s)) @ box


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class Exclusions:
    """排除/缩放对：pairs [E,2]（i ≠ j，每对一次），scale [E]（0 = 完全排除，如 1-4 取 1/1.2）。

    所有后端统一按 "全对能量 − Σ (1 − s) k q_i q_j / r_ij" 处理（周期时 r 取最小像）。
    """
    pairs: jnp.ndarray
    scale: jnp.ndarray

    @classmethod
    def create(cls, pairs, scale=None):
        p = np.asarray(pairs, dtype=np.int32).reshape(-1, 2)
        s = np.zeros(len(p)) if scale is None else np.broadcast_to(np.asarray(scale, float), (len(p),))
        return cls(jnp.asarray(p), jnp.asarray(s))

    def tree_flatten(self):
        return (self.pairs, self.scale), None

    @classmethod
    def tree_unflatten(cls, _, ch):
        return cls(*ch)


def exclusion_correction(coords, q, excl: Exclusions | None, box=None):
    """−Σ (1 − s) q_i q_j / r_ij（未乘 k/eps）。"""
    if excl is None or excl.pairs.shape[0] == 0:
        return jnp.zeros((), q.dtype)
    i, j = excl.pairs[:, 0], excl.pairs[:, 1]
    d = coords[j] - coords[i]
    if box is not None:
        d = min_image(d, box)
    r = jnp.linalg.norm(d, axis=-1)
    return -jnp.sum((1.0 - excl.scale) * q[i] * q[j] / r)
