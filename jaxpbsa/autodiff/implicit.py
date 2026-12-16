"""3.0 M07：PB 解对离散场的隐式微分，前向与反向模式（细化稿 §6.1；计划
docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-m07.md）。

u* = g + v*，F(v*; f) = 0（``Lowered.residual``，内点）。对场的切线 ḟ：
    K v̇ = −∂F/∂f · ḟ（内点），K = A + κ̄² f′(u*)（对称正定），u̇ = v̇ + ġ（壳层）。
原语用 ``jax.custom_jvp`` 包住 ``Lowered.solve``（Newton/PCG 不展开）；切线方程走
``jax.lax.custom_linear_solve``，它对右端线性且可转置，所以 ``jax.grad`` 由 JAX 转置得到，
``jax.jvp`` 直接用这条规则。不用 ``jax.lax.custom_root``：它的 tangent_solve 拿不到 u*，
不能用 K 的 Jacobi/MG 预条件。

限制：切线（及转置）求解的收敛状态不返回；``grad_valid`` 只反映前向求解。
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from ..engine.result import SolveResult
from ..functional.lower import Lowered
from ..pb.single_state import PBProblem, SolveConfig
from ..pb.solver import pcg_solve


def _float0_like(x):
    return np.zeros(np.shape(x), dtype=jax.dtypes.float0)


@partial(jax.custom_jvp, nondiff_argnums=(0, 1, 2))
def _solve(L: Lowered, cfg: SolveConfig, tangent_tol: float, f: PBProblem):
    r = L.solve(f, cfg)
    return tuple(r)


@_solve.defjvp
def _solve_jvp(L, cfg, tangent_tol, primals, tangents):
    (f,), (fdot,) = primals, tangents
    out = _solve(L, cfg, tangent_tol, f)
    u = out[0]
    mask = L.mask
    v = jnp.where(mask, u, 0.0)

    # ∂F/∂f·ḟ at fixed v（壳层 g 的切线经 compose 进入残差）
    _, dres = jax.jvp(lambda ff: L.residual(v, ff), (f,), (fdot,))
    rhs = -dres * mask

    op = L.linearize(v, f)
    diag = op.diagonal()
    pre = L.make_preconditioner(op, cfg)

    def pcg(matvec, b):
        b = L.project_rhs(b)                 # 周期无盐（奇异）：转置右端投影到值域（审查 I4）
        x, _, _, _ = pcg_solve(op.apply_full, b, jnp.zeros_like(b), diag, mask, precond=pre,
                               tol=tangent_tol, max_iter=cfg.max_iter)
        return x

    vdot = jax.lax.custom_linear_solve(op.matvec, rhs, pcg, symmetric=True)
    udot = vdot * mask + jnp.where(mask, 0.0, fdot.u_bc)
    tangent_out = (udot,) + tuple(
        _float0_like(o) if jnp.issubdtype(o.dtype, jnp.integer) or o.dtype == jnp.bool_
        else jnp.zeros_like(o) for o in out[1:])
    return out, tangent_out


def implicit_solve(L: Lowered, f: PBProblem, cfg: SolveConfig,
                   tangent_tol: float | None = None) -> SolveResult:
    """与 ``L.solve`` 相同的前向结果；u 对 f 的全部字段可微（jvp 与 grad）。"""
    ttol = float(cfg.tol if tangent_tol is None else tangent_tol)
    return SolveResult(*_solve(L, cfg, ttol, f))


def make_implicit_energy(model, grid, r_max: float, cfg: SolveConfig, reference_boundary: str | None = None,
                         tangent_tol: float | None = None):
    """U(coords Å, q, radii Å) = ΔJ* − ΔW_out（kcal/mol），经 ``implicit_solve``，可任意阶
    jax.grad / jvp / jacfwd（与 ``Engine.energy`` 同一能量，单位不同）。"""
    from ..constants import KT_TO_KCAL
    from ..functional.lower import lower
    rb = reference_boundary if reference_boundary is not None else (
        model.default_reference_boundary())
    ls, lr = lower(model, grid, r_max), lower(model.reference(rb), grid, r_max)

    def energy(c, q, r):
        fs, fr = ls.fields(c, q, r), lr.fields(c, q, r)
        us = implicit_solve(ls, fs, cfg, tangent_tol).u
        ur = implicit_solve(lr, fr, cfg, tangent_tol).u
        dw = ls.exterior_energy(c, q, r) - lr.exterior_energy(c, q, r)
        return (ls.energy(us, fs) - lr.energy(ur, fr) - dw) * KT_TO_KCAL

    return energy


def energy_adjoint_report(L: Lowered, fields_fn, x, cfg: SolveConfig):
    """能量 J*(x) = J(u*(x), x) 的伴随：K λ = F(u*)（前向残差，内点），dJ*/dx = J_x + c·λᵀ F_x。

    ``jax.grad`` 穿过 ``implicit_solve`` 时这个伴随方程在 ``custom_linear_solve`` 的转置里解，状态码出不来
    （总稿 §7.3 要求报告 adjoint residual）。这里用同一算符、同一预条件、同一 tol 显式再解一次，返回
    状态与梯度修正项 +c·λᵀ F_x（对 x 的梯度，kT 单位）。pcg 的收敛判据含绝对容差 atol = 1e-12，
    右端（前向残差）很小时会按绝对判据收敛，此时 relative_residual 可以大于 tol。右端是前向残差，所以 λ 与修正项都很小；
    修正项应等于（隐式梯度 − 包络梯度）。fields_fn(x) -> PBProblem。
    """
    from ..engine.result import linear_status
    from ..functional.discrete import metric_constant
    f = fields_fn(x)
    res = L.solve(f, cfg)
    mask = L.mask
    v = jnp.where(mask, jax.lax.stop_gradient(res.u), 0.0)
    rhs = L.project_rhs(L.residual(v, f) * mask)
    op = L.linearize(v, f)
    pre = L.make_preconditioner(op, cfg)
    lam, it, rr, conv = pcg_solve(op.apply_full, rhs, jnp.zeros_like(rhs), op.diagonal(), mask, precond=pre,
                                  tol=cfg.tol, max_iter=cfg.max_iter)
    lam = jax.lax.stop_gradient(lam)
    c = metric_constant(L.grid.h) * L.t_scale ** 2   # 与 Lowered.energy 同一度量（任务 7）
    # J_u·u_x = (−c F)ᵀ(−K⁻¹ F_x) = +c λᵀ F_x（第一版写成负号，探针差值正好两倍，2026-12-05）
    corr = jax.grad(lambda xx: c * jnp.sum(lam * L.residual(v, fields_fn(xx))))(x)
    return {"status": linear_status(conv, it, rr, cfg.max_iter), "iterations": it, "relative_residual": rr,
            "rhs_norm": jnp.linalg.norm(rhs), "lambda_norm": jnp.linalg.norm(lam), "grad_correction": corr,
            "forward_status": res.status}



def observable_adjoint_report(L: Lowered, fields_fn, obs_fn, x, cfg: SolveConfig):
    """L(x) = obs(u*(x), x) 的伴随梯度与伴随求解状态（总稿 §7.3；2026-12-16 第一阶段任务 4）。

    u* = g + v*，F(v*; f(x)) = 0（``Lowered.residual``，内点）。K λ = (∂obs/∂u)ᵀ（内点），
    dL/dx = ∂obs/∂x + (∂obs/∂u)|壳层 · ∂g/∂x − λᵀ ∂F/∂f · ∂f/∂x。用与前向同一算符、同一预条件、同一 tol 显式解伴随，
    返回状态码（``custom_linear_solve`` 的转置里解时状态出不来）。fields_fn(x) -> PBProblem；obs_fn(u, x) -> 标量。
    """
    from ..engine.result import linear_status
    f = fields_fn(x)
    res = L.solve(f, cfg)
    mask = L.mask
    u = jax.lax.stop_gradient(res.u)
    v = jnp.where(mask, u, 0.0)
    val, (g_u, g_x) = jax.value_and_grad(obs_fn, argnums=(0, 1))(u, x)
    rhs = L.project_rhs(g_u * mask)          # 奇异时 ∂obs/∂u 投影到值域，零模对梯度无贡献（审查 I4）
    op = L.linearize(v, f)
    pre = L.make_preconditioner(op, cfg)
    lam, it, rr, conv = pcg_solve(op.apply_full, rhs, jnp.zeros_like(rhs), op.diagonal(), mask, precond=pre,
                                  tol=cfg.tol, max_iter=cfg.max_iter)
    lam = jax.lax.stop_gradient(lam)
    g_shell = jax.grad(lambda xx: jnp.sum(jnp.where(mask, 0.0, g_u * fields_fn(xx).u_bc)))(x)
    corr = jax.grad(lambda xx: jnp.sum(lam * L.residual(v, fields_fn(xx))))(x)
    return {"value": val, "grad": g_x + g_shell - corr,
            "status": linear_status(conv, it, rr, cfg.max_iter), "iterations": it, "relative_residual": rr,
            "forward_status": res.status}
