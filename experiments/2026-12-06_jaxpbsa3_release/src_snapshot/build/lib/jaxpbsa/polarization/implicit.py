"""3.0 M11 §2：z*(x) 的隐式微分、能量、包络力、HVP。

切线：ż = ż_p + w，ż_p 是约束特解（q̇ = Q̇_g/n_g），w 在零空间上解 P K w = −P(∂_x∇_zF·ẋ + K ż_p)，
走 ``custom_linear_solve``（对称，同一投影 CG），所以 jvp、grad、fwd-over-rev 都可用（同 M07 写法）。
切线求解的收敛状态不返回；``grad_valid`` 只反映前向求解。
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .functional import PolModel, PolParams, diagonal, functional, gradient_fn, unpack
from .solvers import PolResult, _Constraint, projected_cg, solve


def _float0_like(x):
    return np.zeros(np.shape(x), dtype=jax.dtypes.float0)


@partial(jax.custom_jvp, nondiff_argnums=(0, 1))
def _solve(model: PolModel, opts: tuple, coords, p: PolParams, Q):
    tol, max_iter, _ = opts
    return tuple(solve(model, coords, p, Q, tol, max_iter))


@_solve.defjvp
def _solve_jvp(model, opts, primals, tangents):
    coords, p, Q = primals
    cdot, pdot, Qdot = tangents
    out = _solve(model, opts, coords, p, Q)
    z = out[0]
    _, _, ttol = opts
    n = coords.shape[0]
    con = _Constraint(model, n)
    g = gradient_fn(model)

    def matvec(v):
        return jax.jvp(lambda zz: g(zz, coords, p), (z,), (v,))[1]

    _, dgx = jax.jvp(lambda c, pp: g(z, c, pp), (coords, p), (cdot, pdot))
    zp = con.particular(Qdot, z.dtype) if model.charges else jnp.zeros_like(z)
    rhs = -(dgx + matvec(zp))
    dinv = 1.0 / diagonal(model, p)

    def tsolve(mv, b):
        w, _, _, _ = projected_cg(mv, b, jnp.zeros_like(b), dinv, con, ttol, opts[1])
        return w

    w = jax.lax.custom_linear_solve(matvec, rhs, tsolve, symmetric=True)
    tan = (zp + w,) + tuple(_float0_like(o) if jnp.issubdtype(o.dtype, jnp.integer) or o.dtype == jnp.bool_
                            else jnp.zeros_like(o) for o in out[1:])
    return out, tan


def implicit_solve(model: PolModel, coords, p: PolParams, Q=None, tol=1e-10, max_iter=1000, tangent_tol=None):
    """与 ``solve`` 相同的前向结果；z* 对坐标、参数、组总电荷 Q 可微。"""
    coords = jnp.asarray(coords)
    if Q is None:
        Q = jnp.zeros(model.n_groups(coords.shape[0]) if model.charges else 1, coords.dtype)
    opts = (float(tol), int(max_iter), float(tol if tangent_tol is None else tangent_tol))
    return PolResult(*_solve(model, opts, coords, p, jnp.asarray(Q, coords.dtype)))


def make_energy(model: PolModel, tol=1e-10, max_iter=1000, tangent_tol=None):
    """E*(coords, p, Q) = F(z*, ·)，穿过隐式解，任意阶可微。"""
    def fn(coords, p, Q):
        r = implicit_solve(model, coords, p, Q, tol, max_iter, tangent_tol)
        return functional(model, r.z, coords, p)
    return fn


def make_energy_force(model: PolModel, tol=1e-10, max_iter=1000):
    """包络：在 z* 处对 x 求 ∂F/∂x（z* stop_gradient）。返回 jit 后的 fn(coords, p, Q) -> dict。"""
    g = gradient_fn(model)

    @jax.jit
    def fn(coords, p, Q):
        r = solve(model, coords, p, Q, tol, max_iter)
        z = jax.lax.stop_gradient(r.z)
        e, (gc, gp) = jax.value_and_grad(lambda c, pp: functional(model, z, c, pp), argnums=(0, 1))(coords, p)
        n = coords.shape[0]
        q, mu = unpack(model, z, n)
        con = _Constraint(model, n)
        lam = con.multipliers(g(z, coords, p)) if model.charges else jnp.zeros(0, coords.dtype)
        return {"energy": e, "forces": -gc, "dE_dparams": gp, "q": q, "mu": mu, "lambda": lam,
                "status": r.status, "iterations": r.iterations, "relative_residual": r.relative_residual,
                "grad_valid": r.grad_valid}

    return fn
