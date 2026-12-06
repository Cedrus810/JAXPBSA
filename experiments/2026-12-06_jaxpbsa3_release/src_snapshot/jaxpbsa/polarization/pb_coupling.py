"""3.0 M11 §3：QEq 电荷在线性 PB 反应场中的联合求解（只电荷）。

F_tot(q) = F_QEq(q) + U_PB(q)，U_PB = ½qᵀK_rf q（M05/M06 的 U = ΔJ* − ΔW_out，线性 PB 时对 q 精确二次）；
K_rf v = 包络梯度 dE/dq（每次 2 次 PB 求解）。

防重复计数（总稿 §8.3）：QEq 的库仑核是真空核，U_PB 只含反应场（溶剂态 − 参考态），所以 PB 模型应取
ε_in = 1；否则溶质内部的介电屏蔽与真空核不一致。输出 ``consistent_dielectric``，不拦运行。

力用包络：q* 处 −(∂F_QEq/∂R + ∂U_PB/∂R)。dq*/dR 与 HVP 不提供（需要 PB 的二阶混合导数穿过 QEq 求解）。
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from ..autodiff.envelope import make_energy_force as pb_energy_force
from ..engine.result import CONVERGED
from .functional import PolModel, PolParams, diagonal, functional
from .solvers import _Constraint, linear_parts, projected_cg


def make_qeq_pb(model: PolModel, pb_model, grid, r_max: float, pb_cfg, tol: float = 1e-8, max_iter: int = 200,
                reference_boundary: str | None = None):
    if model.dipoles or not model.charges:
        raise ValueError("PB 联合只支持纯电荷 QEq（dipoles=False）")
    if pb_model.nonlinear:
        raise ValueError("PB 联合只支持线性 PB（U_PB 须对 q 二次）")
    rb = reference_boundary if reference_boundary is not None else ("zero" if pb_model.boundary == "zero" else "coulomb")
    ef = pb_energy_force(pb_model, grid, r_max, pb_cfg, rb)

    @jax.jit
    def fn(coords, radii, p: PolParams, Q):
        n = coords.shape[0]
        con = _Constraint(model, n)
        mv_qeq, b = linear_parts(model, coords, p)

        def matvec(v):
            return mv_qeq(v) + ef(coords, v, radii)["dE_dq"]

        z0 = con.feasible_start(Q, coords.dtype)
        q, st, it, rr = projected_cg(matvec, -b, z0, 1.0 / diagonal(model, p), con, tol, max_iter)
        q = jax.lax.stop_gradient(q)
        pb = ef(coords, q, radii)
        e_qeq, g_qeq = jax.value_and_grad(lambda c: functional(model, q, c, p))(coords)
        grad_q = mv_qeq(q) + b + pb["dE_dq"]
        return {"q": q, "energy": e_qeq + pb["energy_kcal_mol"], "energy_qeq": e_qeq,
                "energy_pb": pb["energy_kcal_mol"], "forces": -g_qeq + pb["force_kcal_mol_A"],
                "lambda": con.multipliers(grad_q), "status": st, "iterations": it, "relative_residual": rr,
                "pb_grad_valid": pb["grad_valid"], "grad_valid": (st == CONVERGED) & pb["grad_valid"],
                "consistent_dielectric": pb_model.eps_in == 1.0}

    return fn


# ---------------------------------------------------------------------------------------------------------------
# 可任意阶求导的版本（计划 docs/superpowers/plans/2026-12-06-jaxpbsa-3-0-p1-extensions.md 第 3 项）
# ---------------------------------------------------------------------------------------------------------------
from functools import partial  # noqa: E402

from ..autodiff.implicit import make_implicit_energy  # noqa: E402


def _float0_like(x):
    import numpy as _np
    return _np.zeros(jnp.shape(x), dtype=jax.dtypes.float0)


@partial(jax.custom_jvp, nondiff_argnums=(0, 1, 2))
def _qsolve(F, model, opts, x, Q):
    tol, max_iter, _ = opts
    coords = x[0]
    n = coords.shape[0]
    con = _Constraint(model, n)
    g = jax.grad(F)
    b, matvec = jax.linearize(lambda qq: g(qq, x), jnp.zeros(n, coords.dtype))
    z0 = con.feasible_start(Q, coords.dtype)
    q, st, it, rr = projected_cg(matvec, -b, z0, 1.0 / x[2].eta, con, tol, max_iter)
    return q, st, it, rr


@_qsolve.defjvp
def _qsolve_jvp(F, model, opts, primals, tangents):
    x, Q = primals
    xdot, Qdot = tangents
    out = _qsolve(F, model, opts, x, Q)
    q = out[0]
    n = q.shape[0]
    con = _Constraint(model, n)
    g = jax.grad(F)

    def matvec(v):
        return jax.jvp(lambda qq: g(qq, x), (q,), (v,))[1]

    _, dgx = jax.jvp(lambda xx: g(q, xx), (x,), (xdot,))
    qp = con.particular(Qdot, q.dtype)
    rhs = -(dgx + matvec(qp))
    dinv = 1.0 / x[2].eta

    def tsolve(mv, bb):
        w, _, _, _ = projected_cg(mv, bb, jnp.zeros_like(bb), dinv, con, opts[2], opts[1])
        return w

    w = jax.lax.custom_linear_solve(matvec, rhs, tsolve, symmetric=True)
    return out, (qp + w,) + tuple(_float0_like(o) if jnp.issubdtype(o.dtype, jnp.integer) else jnp.zeros_like(o)
                                  for o in out[1:])


def make_qeq_pb_implicit(model: PolModel, pb_model, grid, r_max: float, pb_cfg, tol: float = 1e-10,
                         max_iter: int = 200, reference_boundary: str | None = None, tangent_tol: float | None = None):
    """QEq + 线性 PB，q* 经隐式解：E(coords, radii, p, Q) 对坐标、半径、参数、Q 任意阶可导（dq*/dR、HVP）。

    U_PB 用 ``autodiff.make_implicit_energy``（PB 解经隐式解，可高阶求导），QEq 的投影 CG 包在 custom_jvp 里
    （切线同一投影 CG，custom_linear_solve）。每次 Hessian 作用都要穿过两态 PB 的隐式解，计算量大，供小体系、
    需要二阶量时用；只要能量与力时用 ``make_qeq_pb``（包络）。返回 fn -> (E kcal/mol, q*, status)。
    """
    if model.dipoles or not model.charges:
        raise ValueError("PB 联合只支持纯电荷 QEq（dipoles=False）")
    if pb_model.nonlinear:
        raise ValueError("PB 联合只支持线性 PB（U_PB 须对 q 二次）")
    u_pb = make_implicit_energy(pb_model, grid, r_max, pb_cfg, reference_boundary, tangent_tol)

    def F(q, x):
        c, r, p = x
        return functional(model, q, c, p) + u_pb(c, q, r)

    opts = (float(tol), int(max_iter), float(tol if tangent_tol is None else tangent_tol))

    def fn(coords, radii, p, Q):
        x = (jnp.asarray(coords), jnp.asarray(radii), p)
        q, st, it, rr = _qsolve(F, model, opts, x, jnp.asarray(Q, x[0].dtype))
        return F(q, x), q, st

    return fn
