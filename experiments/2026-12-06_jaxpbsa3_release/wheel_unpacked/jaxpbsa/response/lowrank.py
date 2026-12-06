"""3.0 M12：响应算符的随机低秩近似 K ≈ Q B Qᵀ（总稿 §9.2）。

B 带符号（不预设定号）。误差只给独立高斯探针的估计 ‖(K − QBQᵀ)ω‖/‖Kω‖（标 estimate），
不给确定性上界：没有可信的谱界（总稿 §9.2 区分 certified bound 与 estimated error）。
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class LowRank(NamedTuple):
    Q: jnp.ndarray          # [N, k] 正交基
    B: jnp.ndarray          # [k, k] 对称
    eigs: jnp.ndarray       # B 的特征值（升序）
    error_estimate: float   # 探针相对残差（estimate）
    n_applies: int
    all_valid: bool

    def apply(self, v):
        return self.Q @ (self.B @ (self.Q.T @ v))

    def energy(self, q):
        return 0.5 * jnp.dot(q, self.apply(q))


def _probe_error(op, Q, B, key, n_probe):
    om = jax.random.normal(key, (op.n, n_probe), dtype=Q.dtype)
    kom, ok = op.apply(om)
    approx = Q @ (B @ (Q.T @ om))
    err = jnp.linalg.norm(kom - approx, axis=0) / jnp.linalg.norm(kom, axis=0)
    return float(jnp.max(err)), bool(jnp.all(ok))


def randomized_lowrank(op, rank: int, oversample: int = 5, key=None, n_power: int = 0,
                       n_probe: int = 4) -> LowRank:
    key = jax.random.PRNGKey(0) if key is None else key
    k1, k2 = jax.random.split(key)
    m = min(op.n, rank + oversample)
    start = op.n_applies
    om = jax.random.normal(k1, (op.n, m), dtype=op.coords.dtype)
    y, ok = op.apply(om)
    valid = bool(jnp.all(ok))
    for _ in range(n_power):
        y, ok = op.apply(jnp.linalg.qr(y)[0])
        valid &= bool(jnp.all(ok))
    q = jnp.linalg.qr(y)[0]
    kq, ok = op.apply(q)
    valid &= bool(jnp.all(ok))
    b = q.T @ kq
    b = 0.5 * (b + b.T)
    w, v = jnp.linalg.eigh(b)
    # 按 |特征值| 截到 rank
    idx = jnp.argsort(-jnp.abs(w))[:rank]
    q_r = q @ v[:, idx]
    b_r = jnp.diag(w[idx])
    err, ok_p = _probe_error(op, q_r, b_r, k2, n_probe)
    return LowRank(q_r, b_r, jnp.sort(w[idx]), err, op.n_applies - start, valid and ok_p)


def adaptive_lowrank(op, tol: float, block: int = 8, max_rank: int | None = None, key=None,
                     n_probe: int = 4) -> LowRank:
    """逐块扩充基，直到探针相对残差 ≤ tol 或达到 max_rank。"""
    key = jax.random.PRNGKey(0) if key is None else key
    max_rank = op.n if max_rank is None else min(max_rank, op.n)
    start = op.n_applies
    q = jnp.zeros((op.n, 0), dtype=op.coords.dtype)
    kq = jnp.zeros((op.n, 0), dtype=op.coords.dtype)
    valid = True
    while True:
        key, k1, k2 = jax.random.split(key, 3)
        m = min(block, max_rank - q.shape[1])
        om = jax.random.normal(k1, (op.n, m), dtype=q.dtype)
        om = om - q @ (q.T @ om)
        om = om - q @ (q.T @ om)
        qn = jnp.linalg.qr(om)[0]
        kqn, ok = op.apply(qn)
        valid &= bool(jnp.all(ok))
        # 用 K 的像扩充：新方向取 K·qn 的正交补（Krylov 式），提高对主子空间的捕获
        y = kqn - q @ (q.T @ kqn)
        y = y - q @ (q.T @ y)
        qy = jnp.linalg.qr(y)[0]
        kqy, ok = op.apply(qy)
        valid &= bool(jnp.all(ok))
        q = jnp.concatenate([q, qy], axis=1)
        kq = jnp.concatenate([kq, kqy], axis=1)
        b = q.T @ kq
        b = 0.5 * (b + b.T)
        err, ok_p = _probe_error(op, q, b, k2, n_probe)
        valid &= ok_p
        if err <= tol or q.shape[1] >= max_rank:
            w, v = jnp.linalg.eigh(b)
            return LowRank(q @ v, jnp.diag(w), w, err, op.n_applies - start, valid)
