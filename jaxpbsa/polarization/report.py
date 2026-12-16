"""极化 / QEq 观测量的伴随梯度与伴随求解状态（2026-12-16 第一阶段任务 5；收尾计划 §B 第 1 行）。

z*(x) 满足 P ∇_z F(z*, x) = 0（约束零空间上驻值）。观测量 L(x) = obs(z*(x), x)：
K λ = P ∂obs/∂z（同一投影 CG、同一对角预条件），dL/dx = ∂obs/∂x − λᵀ ∂(∇_z F)/∂x。
``implicit.py`` 的切线求解在 ``custom_linear_solve`` 里，状态码出不来；这里显式再解一次并返回状态。
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from ..engine.result import outputs_finite
from .functional import diagonal, gradient_fn
from .solvers import _Constraint, projected_cg, solve


def adjoint_report(model, coords, p, Q, obs_fn, tol=1e-10, max_iter=1000):
    """obs_fn(z, coords) -> 标量。返回 value、grad_coords、伴随 status / iterations / relative_residual、
    forward_status、grad_valid（前向与伴随都收敛 ∧ 输出有限）。"""
    coords = jnp.asarray(coords)
    n = coords.shape[0]
    if Q is None:
        Q = jnp.zeros(model.n_groups(n) if model.charges else 1, coords.dtype)
    r = solve(model, coords, p, jnp.asarray(Q, coords.dtype), tol, max_iter)
    z = jax.lax.stop_gradient(r.z)
    con = _Constraint(model, n)
    g = gradient_fn(model)
    val, (g_z, g_x) = jax.value_and_grad(obs_fn, argnums=(0, 1))(z, coords)

    def K(v):
        return jax.jvp(lambda zz: g(zz, coords, p), (z,), (v,))[1]

    dinv = 1.0 / diagonal(model, p)
    # projected_cg 返回 (z, status, iterations, relres)（polarization/solvers.py:75）
    lam, st, it, rr = projected_cg(K, g_z, jnp.zeros_like(z), dinv, con, tol, max_iter)
    lam = jax.lax.stop_gradient(lam)
    corr = jax.grad(lambda c: jnp.sum(lam * g(z, c, p)))(coords)
    grad = g_x - corr
    ok = (st == 0) & (r.status == 0) & outputs_finite(val, grad)
    return {"value": val, "grad_coords": grad, "status": st, "iterations": it, "relative_residual": rr,
            "forward_status": r.status, "grad_valid": ok}
