"""3.0 M10 §1：开放边界库仑直接求和（分块 O(N²)，精确和）。"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from ..constants import COULOMB_K
from .cell import Exclusions, exclusion_correction


def coulomb_open(coords, q, exclusions: Exclusions | None = None, eps: float = 1.0, block: int = 128):
    """E = ½ Σ_{i≠j} k q_i q_j / (eps r_ij) − 排除修正；kcal/mol。

    按行分块：每块算 [block, N] 再归约，不展开 [N, N]（与 `pb.operator.coulomb_boundary_values` 同一写法）。
    i = j 用双 where 屏蔽，梯度不出 NaN。
    """
    coords = jnp.asarray(coords)
    q = jnp.asarray(q, coords.dtype)
    n = coords.shape[0]
    nb = -(-n // block)
    pad = nb * block - n
    idx = jnp.concatenate([jnp.arange(n), jnp.full((pad,), -1)]).reshape(nb, block)

    def row_block(ids):
        valid = ids >= 0
        ii = jnp.where(valid, ids, 0)
        d = coords[ii][:, None, :] - coords[None, :, :]
        r2 = jnp.sum(d * d, axis=-1)
        same = (ii[:, None] == jnp.arange(n)[None, :]) | (r2 == 0)  # 自身与重合位点（如 padding 槽位）不计
        r = jnp.sqrt(jnp.where(same, 1.0, r2))
        e = jnp.where(same, 0.0, q[ii][:, None] * q[None, :] / r)
        return jnp.sum(jnp.where(valid[:, None], e, 0.0))

    pair = 0.5 * jnp.sum(jax.lax.map(row_block, idx))
    return COULOMB_K / eps * (pair + exclusion_correction(coords, q, exclusions))
