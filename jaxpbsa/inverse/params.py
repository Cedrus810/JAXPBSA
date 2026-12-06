"""3.0 M13b：带约束的参数化（总稿 §11）。

- 电荷：q = q₀ + B θ，B 的列是"每组总电荷为 0"子空间的正交基，所以任意 θ 都保持每组（分子）总电荷。
- 半径：r = r_min + softplus(θ)，保证正值。
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


class ChargeParam:
    def __init__(self, q0, groups=None):
        q0 = np.asarray(q0, float)
        n = q0.size
        groups = np.zeros(n, int) if groups is None else np.asarray(groups)
        # 约束矩阵 C：每组一行（组内为 1）；B = C 的零空间正交基
        labels = np.unique(groups)
        C = np.stack([(groups == g).astype(float) for g in labels])
        _, s, vt = np.linalg.svd(C)
        rank = int(np.sum(s > 1e-12))
        self.B = jnp.asarray(vt[rank:].T)            # [N, N − n_groups]
        self.q0 = jnp.asarray(q0)
        self.groups = groups
        self.n_params = int(self.B.shape[1])

    def __call__(self, theta):
        return self.q0 + self.B @ theta

    def theta_of(self, q):
        """q 的组内总电荷与 q₀ 相同时，返回对应 θ（正交投影）。"""
        return self.B.T @ (jnp.asarray(q) - self.q0)


class RadiusParam:
    def __init__(self, r_min: float = 0.5):
        self.r_min = float(r_min)

    def __call__(self, theta):
        return self.r_min + jax.nn.softplus(theta)

    def theta_of(self, r):
        x = jnp.asarray(r) - self.r_min
        return jnp.log(jnp.expm1(x))
