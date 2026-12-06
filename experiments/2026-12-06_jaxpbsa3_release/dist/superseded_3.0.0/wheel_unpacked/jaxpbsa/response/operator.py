"""3.0 M12：原子空间静态反应场响应算符（总稿 §9.1；计划 docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-m12.md）。

线性 PB、几何固定时 U(q) = ΔJ* − ΔW_out 是电荷的二次型：U = ½ qᵀ K q，K = ∂²U/∂q²（对称），
K v = ∇_q U |_{q=v}（M06 包络梯度，每次作用 2 次 PCG）。单位 kcal/mol/e²。
非线性模型不是二次型，构造时拒绝（工作点处的微分响应用 M08 HVP）。
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ..autodiff.envelope import make_energy_force
from ..functional.model import PBModel
from ..pb.grid import GridSpec
from ..pb.single_state import SolveConfig


class ResponseOperator:
    def __init__(self, model: PBModel, grid: GridSpec, r_max: float, coords, radii, cfg: SolveConfig,
                 reference_boundary: str | None = None):
        if model.nonlinear:
            raise ValueError("ResponseOperator 只用于线性模型；非线性 PB 的响应依赖工作点（用 make_hvp）")
        self.model, self.grid, self.cfg = model, grid, cfg
        self.reference_boundary = (reference_boundary if reference_boundary is not None
                                   else ("zero" if model.boundary == "zero" else "coulomb"))
        self.coords = jnp.asarray(coords)
        self.radii = jnp.asarray(radii)
        self.n = int(self.coords.shape[0])
        ef = make_energy_force(model, grid, r_max, cfg, self.reference_boundary)
        c, r = self.coords, self.radii

        def one(v):
            o = ef(c, v, r)
            return o["dE_dq"], o["grad_valid"]

        self._one = jax.jit(one)
        self._many = jax.jit(jax.vmap(one, in_axes=1, out_axes=(1, 0)))
        self.n_applies = 0

    def valid_for(self, coords, radii) -> bool:
        """几何与构建时逐元素相等（不用 hash）。"""
        c, r = np.asarray(coords), np.asarray(radii)
        return (c.shape == self.coords.shape and r.shape == self.radii.shape
                and bool(np.array_equal(c, np.asarray(self.coords)))
                and bool(np.array_equal(r, np.asarray(self.radii))))

    def apply(self, v):
        """K v（v: [N] 或 [N, m]）；返回 (K v, grad_valid)。"""
        v = jnp.asarray(v, self.coords.dtype)
        if v.ndim == 1:
            self.n_applies += 1
            return self._one(v)
        self.n_applies += int(v.shape[1])
        return self._many(v)

    def bilinear(self, u, v):
        kv, ok = self.apply(v)
        return jnp.dot(jnp.asarray(u, kv.dtype), kv), ok

    def energy(self, q):
        """½ qᵀ K q（kcal/mol）。"""
        kq, ok = self.apply(q)
        return 0.5 * jnp.dot(jnp.asarray(q, kq.dtype), kq), ok

    def dense(self, block: int = 16):
        """逐列组装稠密 K（N 次作用，按 block 列批量）。"""
        cols, oks = [], []
        eye = jnp.eye(self.n, dtype=self.coords.dtype)
        for s in range(0, self.n, block):
            kc, ok = self.apply(eye[:, s:s + block])
            cols.append(kc)
            oks.append(ok)
        return jnp.concatenate(cols, axis=1), jnp.concatenate(oks)
