"""3.0 M13b：能量 / 力拟合损失与梯度、可辨识性（总稿 §11）。不绑定优化器。

- 能量拟合：L = Σ_m w_m (U_m(θ) − U_m^ref)²。梯度经包络的 dE/dq、dE/dradii 链到 θ（每构象 2 次求解）。
- 力拟合：L = Σ_m w_m ‖F_m(θ) − F_m^ref‖²，F = −∇_x U。对 θ 的梯度是混合二阶导数，由 jax.grad 反向
  穿过隐式解（``make_implicit_energy``）得到。
- 可辨识性：预测对 θ 的雅可比（jacfwd 经隐式解）的奇异值。
单位：能量 kcal/mol，力 kcal/mol/Å。
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ..autodiff.envelope import make_energy_force
from ..autodiff.implicit import make_implicit_energy


def make_energy_fit(model, grid, r_max, cfg, conformations, u_ref, qparam, rparam=None, weights=None,
                    radii_fixed=None, reference_boundary=None):
    """返回 ``fn(theta_q, theta_r=None) -> (loss, grad_q, grad_r, aux)``。

    conformations: [M, N, 3]（Å）。rparam 为 None 时半径固定为 ``radii_fixed``。
    """
    ef = make_energy_force(model, grid, r_max, cfg,
                           reference_boundary or ("zero" if model.boundary == "zero" else "coulomb"))
    confs = [jnp.asarray(c) for c in conformations]
    u_ref = np.asarray(u_ref, float)
    w = np.ones(len(confs)) if weights is None else np.asarray(weights, float)

    def fn(theta_q, theta_r=None):
        q = qparam(theta_q)
        if rparam is not None:
            r, r_vjp = jax.vjp(rparam, theta_r)
        else:
            r = jnp.asarray(radii_fixed)
        loss, gq, gr, us, ok = 0.0, jnp.zeros_like(q), jnp.zeros_like(r), [], True
        for m, c in enumerate(confs):
            o = ef(c, q, r)
            res = float(o["energy_kcal_mol"]) - u_ref[m]
            loss += w[m] * res * res
            gq = gq + 2 * w[m] * res * o["dE_dq"]
            gr = gr + 2 * w[m] * res * o["dE_dradii"]
            us.append(float(o["energy_kcal_mol"]))
            ok &= bool(o["grad_valid"])
        g_tq = qparam.B.T @ gq
        g_tr = r_vjp(gr)[0] if rparam is not None else None
        return loss, g_tq, g_tr, {"U": us, "grad_valid": ok}

    return fn


def make_force_fit(model, grid, r_max, cfg, conformations, f_ref, qparam, radii, weights=None,
                   reference_boundary=None):
    """返回 jit 的 ``fn(theta_q) -> (loss, grad)``，力 F = −∇_x U 经隐式解，梯度为混合二阶导数。"""
    energy = make_implicit_energy(model, grid, r_max, cfg, reference_boundary)
    confs = jnp.asarray(np.asarray(conformations))
    f_ref = jnp.asarray(np.asarray(f_ref))
    r = jnp.asarray(radii)
    w = jnp.ones(confs.shape[0]) if weights is None else jnp.asarray(weights)

    def loss(theta_q):
        q = qparam(theta_q)
        tot = 0.0
        for m in range(confs.shape[0]):
            f = -jax.grad(energy, argnums=0)(confs[m], q, r)
            tot = tot + w[m] * jnp.sum((f - f_ref[m]) ** 2)
        return tot

    return jax.jit(jax.value_and_grad(loss))


def sensitivity_svd(pred_fn, theta):
    """预测（向量）对 θ 的雅可比奇异值与右奇异向量（jacfwd，经隐式解）。"""
    jac = np.asarray(jax.jacfwd(pred_fn)(jnp.asarray(theta)))
    jac = jac.reshape(-1, jac.shape[-1])
    _, s, vt = np.linalg.svd(jac, full_matrices=False)
    return s, vt
