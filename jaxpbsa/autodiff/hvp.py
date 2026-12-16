"""3.0 M08：两态反应场能量的约化 Hessian–向量积（细化稿 §6.2；计划
docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-m08.md）。

U(x) = J(u*(x), x) − W_out(x)（盒外场能只依赖 x，见 envelope.py），包络梯度 g(x, u) = ∂U/∂x|_u。
    H ẋ = d/dε g(x + εẋ, u*(x + εẋ)) = J_xx ẋ + J_xu u̇，u̇ = −K⁻¹ F_x ẋ
即 J_xx − J_xv J_vv⁻¹ J_vx（F = −J_u/c，K = −J_uu/c）。u̇ 由 M07 ``implicit_solve`` 的前向规则给出：
每个方向一次切线 PCG。不构造稠密 Hessian。多方向用 vmap，原解只算一次。
只对 ``capabilities()["hvp"]`` 为真的模型开放（spl4 电荷 + spl4 表面；细化稿 §3）。
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from ..constants import KT_TO_KCAL
from ..functional.lower import lower
from ..functional.model import PBModel
from ..pb.grid import GridSpec
from ..pb.single_state import SolveConfig
from ..engine.result import finite_inputs
from .implicit import implicit_solve


def make_hvp(model: PBModel, grid: GridSpec, r_max: float, cfg: SolveConfig,
             reference_boundary: str = "zero", tangent_tol: float | None = None, diagnostics: bool = False):
    """返回 jit 后的 ``fn(coords, q, radii, t_coords, t_q, t_radii) -> (Hc, Hq, Hr)``（kcal/mol 单位）。

    t_* 可以带一个前导批维（多方向），此时输出同样带该维。

    ``diagnostics=True`` 时额外返回第四项 dict（整体收口 C2，总稿 §7.3）：
    - ``tangent_relres_solvent`` / ``tangent_relres_ref``：切线方程相对残差 ‖K v̇ + F_f ḟ‖/‖F_f ḟ‖（内点），
      用 jvp 直接算 dF = F_v v̇ + F_f ḟ，不另求解；
    - ``forward_valid``：两态前向求解的 ``grad_valid``。
    切线求解本身在 ``custom_linear_solve`` 里，状态码出不来，所以用事后残差报告。
    """
    if not model.capabilities()["hvp"]:
        raise ValueError(f"模型不支持 HVP（光滑阶 {model.smoothness_order()} < 2）：{model.model_id()}")
    model.check_reference_boundary(reference_boundary)
    Ls = lower(model, grid, r_max)
    Lr = lower(model.reference(reference_boundary), grid, r_max)

    def delta_j(x, us, ur):
        c, q, r = x
        dj = Ls.energy(us, Ls.fields(c, q, r)) - Lr.energy(ur, Lr.fields(c, q, r))
        dw = Ls.exterior_energy(c, q, r) - Lr.exterior_energy(c, q, r)   # 盒外场能，见 envelope.py
        return (dj - dw) * KT_TO_KCAL

    def envelope_grad(x):
        c, q, r = x
        us = implicit_solve(Ls, Ls.fields(c, q, r), cfg, tangent_tol).u
        ur = implicit_solve(Lr, Lr.fields(c, q, r), cfg, tangent_tol).u
        return jax.grad(delta_j, argnums=0)(x, us, ur)

    def one(x, t):
        return jax.jvp(envelope_grad, (x,), (t,))[1]

    def envelope_grad_states(x):
        c, q, r = x
        fs, fr = Ls.fields(c, q, r), Lr.fields(c, q, r)
        rs = implicit_solve(Ls, fs, cfg, tangent_tol)
        rr = implicit_solve(Lr, fr, cfg, tangent_tol)
        ok = rs.grad_valid & rr.grad_valid & finite_inputs(c, q, r)
        return jax.grad(delta_j, argnums=0)(x, rs.u, rr.u), rs.u, rr.u, fs, fr, ok, rs.status, rr.status

    def tangent_relres(L, u, du, f, df):
        m = L.mask
        v, dv = jnp.where(m, u, 0.0), jnp.where(m, du, 0.0)
        _, tot = jax.jvp(lambda vv, ff: L.residual(vv, ff), (v, f), (dv, df))
        _, ref = jax.jvp(lambda ff: L.residual(v, ff), (f,), (df,))
        return jnp.linalg.norm(tot * m) / jnp.linalg.norm(ref * m)

    def one_diag(x, t):
        (g, us, ur, fs, fr, ok, ss, sr), (hv, dus, dur, dfs, dfr, *_) = jax.jvp(envelope_grad_states, (x,), (t,))
        return hv, {"tangent_relres_solvent": tangent_relres(Ls, us, dus, fs, dfs),
                    "tangent_relres_ref": tangent_relres(Lr, ur, dur, fr, dfr), "forward_valid": ok,
                    "status_solvent": ss, "status_ref": sr}     # 第二阶段 T1.3：供失败阶段

    run = one_diag if diagnostics else one

    def fold(res):
        return (*res[0], res[1]) if diagnostics else res

    @jax.jit
    def fn(coords, q, radii, t_coords, t_q, t_radii):
        x, t = (coords, q, radii), (t_coords, t_q, t_radii)
        if t_coords.ndim == coords.ndim:
            return fold(run(x, t))
        return fold(jax.vmap(lambda tt: run(x, tt))(t))

    return fn
