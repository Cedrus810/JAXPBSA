"""周期 QEq（M11 × M10；计划 docs/superpowers/plans/2026-12-06-jaxpbsa-3-0-p1-extensions.md 第 2 项）。

高斯电荷（宽 σ_i）的周期库仑能拆成：
    E = E_point(q)（点电荷周期和：PME 或稠密 Ewald 参考，含自能、背景、表面项约定）
      + k Σ_{i<j, 最小像, r<r_c} q_i q_j [erf(r/σ_ij) − 1]/r   （近程修正，−erfc 型）
σ_ij = √(σ_i² + σ_j²)。近程修正在 r ≫ σ 时为 erfc(r/σ)/r 量级，用截断 r_c 求和；`erfc_tail_bound`
报告截断处的界 k·max|q_iq_j|·erfc(r_c/σ_max)/r_c（按 |q| ≤ 1 估），不拦运行。
F(q) = Σ(χ_i + V_i)q_i + ½Σ η_i q_i² + E，分组总电荷约束同 M11；投影 CG 求解；力与晶胞导数用包络（q* 固定）。
``make_energy`` 给出 q* 经隐式解的能量（dq*/dR、dq*/dbox、HVP；2026-12-06）。
只做电荷（不含偶极）。
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import erf, erfc

from ..constants import COULOMB_K
from ..engine.result import CONVERGED
from ..particle import PME, ewald_reference, min_image
from .functional import PolModel, PolParams
from .solvers import _Constraint, projected_cg


def short_range_correction(coords, q, box, sigma, pairs, n_pairs, cutoff):
    i, j = pairs[:, 0], pairs[:, 1]
    valid = jnp.arange(pairs.shape[0]) < n_pairs
    d = min_image(coords[j] - coords[i], box)
    r2 = jnp.sum(d * d, -1)
    inside = valid & (r2 < cutoff ** 2) & (r2 > 0)
    r = jnp.sqrt(jnp.where(inside, r2, 1.0))
    s = jnp.sqrt(sigma[i] ** 2 + sigma[j] ** 2)
    return COULOMB_K * jnp.sum(jnp.where(inside, q[i] * q[j] * (erf(r / s) - 1.0) / r, 0.0))


class PeriodicQEq:
    """``coulomb="pme"``（默认，需 PME 参数）或 ``"ewald_reference"``（稠密，小体系参考）。

    PME 的实空间截断同时用作近程修正的截断；邻居表在调用时按当前坐标建（容量见 PME.capacity）。
    """

    def __init__(self, model: PolModel, pme: PME | None = None, coulomb: str = "pme", alpha: float | None = None,
                 n_images: int = 3, k_max: int = 10, cutoff: float | None = None, tol: float = 1e-10,
                 max_iter: int = 1000, surface_eps: float | None = None):
        if model.dipoles or not model.charges:
            raise ValueError("周期 QEq 只做电荷（dipoles=False）")
        if coulomb == "pme" and pme is None:
            raise ValueError("coulomb='pme' 需要 PME 对象")
        self.model, self.pme, self.coulomb = model, pme, coulomb
        self.alpha = pme.alpha if pme is not None else alpha
        self.cutoff = pme.cutoff if pme is not None else cutoff
        self.n_images, self.k_max, self.tol, self.max_iter = n_images, k_max, tol, max_iter
        self.surface_eps = pme.surface_eps if pme is not None else surface_eps  # None = tin-foil
        self._pme_point = None if pme is None else PME(pme.mesh, pme.alpha, pme.cutoff, pme.order, pme.capacity,
                                                         pme.eps, pme.surface_eps)

    def _nlist(self, coords, box):
        n = coords.shape[0]
        from ..particle import neighbor_pairs
        cap = (self.pme.capacity if self.pme is not None and self.pme.capacity else max(n * (n - 1) // 2, 1))
        return neighbor_pairs(coords, box, self.cutoff, cap)

    def coulomb_energy(self, coords, q, box, sigma, nlist):
        pairs, n_pairs, _ = nlist
        if self.coulomb == "pme":
            e_pt = self._pme_point.energy(coords, q, box, None, nlist)["energy"]
        else:
            e_pt = ewald_reference(coords, q, box, self.alpha, self.n_images, self.k_max,
                                   surface_eps=self.surface_eps)["energy"]
        return e_pt + short_range_correction(coords, q, box, sigma, pairs, n_pairs, self.cutoff)

    def functional(self, q, coords, box, p: PolParams, nlist):
        return (jnp.dot(p.chi + p.v_ext, q) + 0.5 * jnp.sum(p.eta * q * q)
                + self.coulomb_energy(coords, q, box, p.sigma, nlist))

    def solve(self, coords, box, p: PolParams, Q):
        coords, box = jnp.asarray(coords), jnp.asarray(box)
        n = coords.shape[0]
        nl = self._nlist(coords, box)
        con = _Constraint(self.model, n)
        g = jax.grad(lambda qq: self.functional(qq, coords, box, p, nl))
        b, matvec = jax.linearize(g, jnp.zeros(n, coords.dtype))
        z0 = con.feasible_start(jnp.asarray(Q, coords.dtype), coords.dtype)
        q, st, it, rr = projected_cg(matvec, -b, z0, 1.0 / p.eta, con, self.tol, self.max_iter)
        return q, st, it, rr, nl, con, g

    def energy_and_forces(self, coords, box, p: PolParams, Q):
        """包络：q* 固定，对坐标与晶胞求 ∂F/∂x。返回 kcal/mol、kcal/mol/Å。"""
        q, st, it, rr, nl, con, g = self.solve(coords, box, p, Q)
        q = jax.lax.stop_gradient(q)
        coords, box = jnp.asarray(coords), jnp.asarray(box)
        e, (gc, gb) = jax.value_and_grad(lambda c, bb: self.functional(q, c, bb, p, nl), argnums=(0, 1))(coords, box)
        sig_max = float(np.max(np.asarray(p.sigma))) * math.sqrt(2.0)
        return {"q": q, "energy": e, "forces": -gc, "dE_dbox_cart": gb, "lambda": con.multipliers(g(q)),
                "status": st, "iterations": it, "relative_residual": rr, "grad_valid": st == CONVERGED,
                "overflow": nl[2], "erfc_tail_bound": COULOMB_K * math.erfc(self.cutoff / sig_max) / self.cutoff}

    def make_energy(self, tangent_tol: float | None = None):
        """q* 经隐式解：E(coords, box, p, Q) 对坐标、晶胞、参数、Q 任意阶可导（dq*/dR、dq*/dbox、HVP）。

        邻居表按调用时的坐标建好后固定（整数，切线为零），与 ``energy_and_forces`` 相同；投影 CG 包在 custom_jvp
        里，切线用同一投影 CG（``pb_coupling._qsolve``）。切线求解的收敛状态不返回。返回 fn -> (E, q*, status)。
        """
        from .pb_coupling import _qsolve
        opts = (float(self.tol), int(self.max_iter), float(self.tol if tangent_tol is None else tangent_tol))

        def F(q, x):
            c, bb, p, nl = x
            return self.functional(q, c, bb, p, nl)

        def fn(coords, box, p, Q):
            coords, box = jnp.asarray(coords), jnp.asarray(box)
            nl = jax.tree_util.tree_map(jax.lax.stop_gradient, self._nlist(coords, box))
            x = (coords, box, p, nl)
            q, st, _, _ = _qsolve(F, self.model, opts, x, jnp.asarray(Q, coords.dtype))
            return F(q, x), q, st

        return fn

    def dense_reference(self, coords, box, p: PolParams, Q):
        """稠密 KKT（K = jax.hessian 对 q），用当前的库仑后端；供对照。"""
        coords, box = jnp.asarray(coords), jnp.asarray(box)
        n = coords.shape[0]
        nl = self._nlist(coords, box)
        f = lambda qq: self.functional(qq, coords, box, p, nl)  # noqa: E731
        z = jnp.zeros(n, coords.dtype)
        kmat = np.asarray(jax.hessian(f)(z))
        b = np.asarray(jax.grad(f)(z))
        cmat = _Constraint(self.model, n).matrix()
        g_ = cmat.shape[0]
        a = np.block([[kmat, cmat.T], [cmat, np.zeros((g_, g_))]])
        sol = np.linalg.solve(a, np.concatenate([-b, np.asarray(Q, float)]))
        return {"q": sol[:n], "K": kmat, "energy": float(f(jnp.asarray(sol[:n])))}
