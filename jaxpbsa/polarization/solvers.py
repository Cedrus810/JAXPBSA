"""3.0 M11 §1：稠密 KKT 参考与约束预条件投影 CG。

约束：按组总电荷 Σ_{i∈g} q_i = Q_g（只作用于 q 块）。μ 块无约束。
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..engine.result import CONVERGED, MAX_ITER, NONFINITE, UNSTABLE
from .functional import PolModel, PolParams, diagonal, functional, gradient_fn, pack, unpack


class PolResult(NamedTuple):
    z: jnp.ndarray
    status: jnp.ndarray
    iterations: jnp.ndarray
    relative_residual: jnp.ndarray
    grad_valid: jnp.ndarray


class _Constraint:
    """分组约束的工具（静态组号）。"""

    def __init__(self, model: PolModel, n: int):
        self.model, self.n = model, n
        self.nq = n if model.charges else 0
        self.gid = jnp.asarray(model.group_ids(n)) if model.charges else None
        self.G = model.n_groups(n) if model.charges else 0
        self.count = (jnp.asarray(np.bincount(model.group_ids(n), minlength=self.G), jnp.float64)
                      if model.charges else None)

    def gsum(self, x):
        return jax.ops.segment_sum(x, self.gid, self.G)

    def feasible_start(self, Q, dtype):
        z = jnp.zeros(self.model.size(self.n), dtype)
        if self.nq:
            z = z.at[: self.nq].set((Q / self.count)[self.gid])
        return z

    def particular(self, Qdot, dtype):
        return self.feasible_start(Qdot, dtype)

    def proj_I(self, r):
        """正交投影到约束零空间（q 块减组均值）。"""
        if not self.nq:
            return r
        rq = r[: self.nq]
        return r.at[: self.nq].add(-(self.gsum(rq) / self.count)[self.gid])

    def proj_D(self, r, dinv):
        """约束预条件 P_D = D⁻¹ − D⁻¹Cᵀ(CD⁻¹Cᵀ)⁻¹CD⁻¹。"""
        y = r * dinv
        if not self.nq:
            return y
        dq = dinv[: self.nq]
        corr = self.gsum(y[: self.nq]) / self.gsum(dq)
        return y.at[: self.nq].add(-dq * corr[self.gid])

    def multipliers(self, grad):
        """组化学势 λ_g = mean_g(∂F/∂q)（电负性均衡值；dE*/dQ_g = λ_g）。"""
        return self.gsum(grad[: self.nq]) / self.count

    def matrix(self, dtype=np.float64):
        c = np.zeros((self.G, self.model.size(self.n)), dtype)
        if self.nq:
            c[np.asarray(self.gid), np.arange(self.nq)] = 1.0
        return c


def projected_cg(matvec, rhs, z0, dinv, con: _Constraint, tol: float, max_iter: int):
    """解 P K z = P rhs，z − z0 ∈ 零空间。遇到 pᵀKp ≤ 0 即停并报 UNSTABLE。

    返回 (z, status, iterations, relres)。relres = ‖P_I r‖ / ‖P_I r₀‖。
    残差每步正交投影回零空间（P_I）：不改变 P_D r 与 rᵀP_D r，但去掉了 Cᵀλ 分量（组化学势，量级 10²）。
    不投影时该分量的舍入累积会让迭代在 ~1e-8 处失稳并破坏约束（2026-12-05 实测，见
    experiments/2026-12-05_jaxpbsa3_m11/README.md）。
    """
    r = con.proj_I(rhs - matvec(z0))
    ref = jnp.linalg.norm(con.proj_I(r))
    ref = jnp.where(ref > 0, ref, 1.0)
    y = con.proj_D(r, dinv)

    def relres(r):
        return jnp.linalg.norm(con.proj_I(r)) / ref

    init = (z0, r, y, jnp.dot(r, y), 0, relres(r), jnp.asarray(False))

    def cond(s):
        _, _, _, _, it, rr, bad = s
        return (rr > tol) & (it < max_iter) & ~bad & jnp.isfinite(rr)

    def body(s):
        z, r, p, rz, it, _, _ = s
        kp = matvec(p)
        pkp = jnp.dot(p, kp)
        bad = ~(pkp > 0)
        a = jnp.where(bad, 0.0, rz / jnp.where(bad, 1.0, pkp))
        z = z + a * p
        r = con.proj_I(r - a * kp)
        y = con.proj_D(r, dinv)
        rz_new = jnp.dot(r, y)
        p = y + (rz_new / jnp.where(rz == 0, 1.0, rz)) * p
        return (z, r, p, rz_new, it + 1, relres(r), bad)

    z, r, _, _, it, rr, bad = jax.lax.while_loop(cond, body, init)
    status = jnp.where(bad, UNSTABLE, jnp.where(~jnp.isfinite(rr), NONFINITE,
                                                 jnp.where(rr <= tol, CONVERGED, MAX_ITER))).astype(jnp.int32)
    return z, status, it, rr


def linear_parts(model: PolModel, coords, p: PolParams):
    """(matvec, b)：F = ½zᵀKz + bᵀz + const。"""
    g = gradient_fn(model)
    z0 = jnp.zeros(model.size(coords.shape[0]), coords.dtype)
    b, matvec = jax.linearize(lambda z: g(z, coords, p), z0)
    return matvec, b


def solve(model: PolModel, coords, p: PolParams, Q, tol: float = 1e-10, max_iter: int = 1000) -> PolResult:
    """矩阵自由求解（投影 CG）。不抛异常：状态码见 ``engine.result``。"""
    coords = jnp.asarray(coords)
    n = coords.shape[0]
    con = _Constraint(model, n)
    matvec, b = linear_parts(model, coords, p)
    z0 = con.feasible_start(jnp.asarray(Q, coords.dtype) if model.charges else None, coords.dtype)
    z, st, it, rr = projected_cg(matvec, -b, z0, 1.0 / diagonal(model, p), con, tol, max_iter)
    return PolResult(z, st, it, rr, st == CONVERGED)


def solve_dense(model: PolModel, coords, p: PolParams, Q):
    """稠密 KKT 参考（小体系）。返回 dict：z、λ、K、能量、约化 Hessian 最小特征值、KKT 残差、约束误差。"""
    coords = jnp.asarray(coords)
    n = coords.shape[0]
    con = _Constraint(model, n)
    zz = jnp.zeros(model.size(n), coords.dtype)
    K = np.asarray(jax.hessian(lambda z: functional(model, z, coords, p))(zz))
    b = np.asarray(gradient_fn(model)(zz, coords, p))
    C = con.matrix()
    m = K.shape[0]
    G = C.shape[0]
    A = np.block([[K, C.T], [C, np.zeros((G, G))]])
    rhs = np.concatenate([-b, np.asarray(Q, float).reshape(-1) if G else np.zeros(0)])
    sol = np.linalg.solve(A, rhs)
    z, nu = sol[:m], sol[m:]
    grad = K @ z + b
    if G:
        u, sv, vt = np.linalg.svd(C)
        Z = vt[G:].T
    else:
        Z = np.eye(m)
    red = Z.T @ K @ Z
    out = {"z": z, "K": K, "b": b, "C": C,
           "energy": float(functional(model, jnp.asarray(z), coords, p)),
           "lambda": -nu, "min_reduced_eig": float(np.linalg.eigvalsh(0.5 * (red + red.T)).min()),
           "kkt_residual": float(np.linalg.norm(grad + C.T @ nu) / max(np.linalg.norm(b), 1e-300)),
           "constraint_error": float(np.abs(C @ z - np.asarray(Q, float).reshape(-1)).max()) if G else 0.0}
    return out


__all__ = ["PolResult", "linear_parts", "projected_cg", "solve", "solve_dense", "pack", "unpack"]
