"""3.0 M13a：连续参数路径上的 U(λ)、dU/dλ、d²U/dλ²（总稿 §12；计划
docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-m13.md）。

x(λ) = path(λ) = (coords Å, q e, radii Å)。U 为两态反应场能 ΔJ* − ΔW_out（kcal/mol）。
    dU/dλ  = ∇_x U · x′            （M06 包络梯度）
    d²U/dλ² = x′ᵀ H x′ + ∇_x U · x″ （H x′ 由 M08 make_hvp 沿 (coords, q, radii) 一起给）
这是固定构象上的静电导数，不是系综自由能导数（后者见 ensemble.py）。
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from ..autodiff.envelope import make_energy_force
from ..autodiff.hvp import make_hvp
from ..functional.model import PBModel
from ..pb.grid import GridSpec
from ..pb.single_state import SolveConfig


def make_path_derivatives(model: PBModel, grid: GridSpec, r_max: float, cfg: SolveConfig, path,
                          reference_boundary: str | None = None, second_order: bool = True):
    """返回 ``fn(lam) -> dict(U, dU, d2U, grad_valid)``（kcal/mol）。second_order 需要 hvp 能力。"""
    rb = reference_boundary if reference_boundary is not None else (
        "zero" if model.boundary == "zero" else "coulomb")
    ef = make_energy_force(model, grid, r_max, cfg, rb)
    hvp = make_hvp(model, grid, r_max, cfg, rb) if second_order else None

    def x_and_derivs(lam):
        lam = jnp.asarray(lam, jnp.float64)
        x, dx = jax.jvp(path, (lam,), (jnp.ones_like(lam),))
        _, ddx = jax.jvp(lambda l: jax.jvp(path, (l,), (jnp.ones_like(l),))[1], (lam,), (jnp.ones_like(lam),))
        return x, dx, ddx

    def fn(lam):
        (c, q, r), (dc, dq, dr), (ddc, ddq, ddr) = x_and_derivs(lam)
        o = ef(c, q, r)
        gc, gq, gr = -o["force_kcal_mol_A"], o["dE_dq"], o["dE_dradii"]
        du = jnp.sum(gc * dc) + jnp.sum(gq * dq) + jnp.sum(gr * dr)
        out = {"U": o["energy_kcal_mol"], "dU": du, "grad_valid": o["grad_valid"]}
        if hvp is not None:
            hc, hq, hr = hvp(c, q, r, dc, dq, dr)
            curv = jnp.sum(hc * dc) + jnp.sum(hq * dq) + jnp.sum(hr * dr)
            out["d2U"] = curv + jnp.sum(gc * ddc) + jnp.sum(gq * ddq) + jnp.sum(gr * ddr)
        return out

    return fn
