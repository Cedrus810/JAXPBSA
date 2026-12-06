"""3.0 M02：离散度量、线性驻值泛函与 Dirichlet 算符契约（细化稿 §2.1–§2.2）。

记号同 2.0：u = eφ/kT（kT/e），u = g + v，g 只在壳层（Dirichlet），v 只在内点。
度量 c = h³/(4π l_B,vac)：Σ 节点 × c 得到 kT。均匀网格下 c 是常数，算符的物理伴随就是
坐标转置（细化稿 §2.1），所以 ``rmatvec = matvec``。

线性泛函（只对内点 v 驻值）：
    J(v) = c·[ Σ_int b·u − ½ Σ_faces ε_f (Δu)²/h² − ½ Σ_int κ̄² u² ]，u = g + v
面求和只含至少一端是内点的面（两端都在壳层的面与 v 无关，不计）。
g ≡ 0 时 J* = ½c·bᵀu = 2.0 的 ``state_energy_volume_kT``；g ≠ 0 时两者差边界功
（M00 实测，``docs/JAXPBSA_3_0_M00_BASELINE.md`` §4）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp

from ..constants import BJERRUM_VAC
from ..pb.grid import GridSpec
from ..pb.operator import apply_operator, interior_mask, jacobi_diagonal
from ..pb.single_state import PBProblem


def metric_constant(h: float) -> float:
    """c = h³/(4π l_B,vac)：节点求和 × c → kT。"""
    return h ** 3 / (4.0 * math.pi * BJERRUM_VAC)


def _faces(u, axis):
    n = u.shape[axis]
    return (jax.lax.slice_in_dim(u, 1, n, axis=axis) - jax.lax.slice_in_dim(u, 0, n - 1, axis=axis))


def field_energy(u, eps_x, eps_y, eps_z, mask, h):
    """½ Σ ε_f (Δu)²/h²，只计至少一端是内点的面（节点和，未乘 c）。"""
    tot = jnp.zeros((), u.dtype)
    for ax, e in enumerate((eps_x, eps_y, eps_z)):
        n = mask.shape[ax]
        touch = (jax.lax.slice_in_dim(mask, 0, n - 1, axis=ax)
                 | jax.lax.slice_in_dim(mask, 1, n, axis=ax))
        du = _faces(u, ax)
        tot = tot + jnp.sum(jnp.where(touch, e * du * du, 0.0))
    return 0.5 * tot / (h * h)


def compose(v, problem: PBProblem, mask):
    """u = g + v：壳层取 ``u_bc``，内点取 v。"""
    return jnp.where(mask, v, problem.u_bc)


def linear_functional(v, problem: PBProblem, grid: GridSpec):
    """J(v)，单位 kT。对 v 的内点梯度 = −c·(A u − b)，壳层梯度为 0。"""
    mask = interior_mask(grid)
    u = compose(v, problem, mask)
    c = metric_constant(grid.h)
    src = jnp.sum(jnp.where(mask, problem.b * u, 0.0))
    ion = 0.5 * jnp.sum(jnp.where(mask, problem.kbar2 * u * u, 0.0))
    return c * (src - field_energy(u, problem.eps_x, problem.eps_y, problem.eps_z, mask, grid.h) - ion)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class DirichletOperator:
    """内点 Dirichlet 问题的线性算符契约（总稿 §4.3）。

    matvec(v) = M·A(M·v) + (I − M)·v：内点上是 PB 算符，壳层上是恒等；全网格对称正定
    （ε > 0、κ̄² ≥ 0）。与 ``solve_state_diff`` 的 matvec 相同。
    """
    eps_x: jnp.ndarray
    eps_y: jnp.ndarray
    eps_z: jnp.ndarray
    kbar2: jnp.ndarray
    mask: jnp.ndarray
    h: float = field(metadata=dict(static=True))

    @classmethod
    def from_problem(cls, problem: PBProblem, grid: GridSpec) -> "DirichletOperator":
        return cls(problem.eps_x, problem.eps_y, problem.eps_z, problem.kbar2,
                   interior_mask(grid), float(grid.h))

    def apply_full(self, u):
        """2.0 的 A u（全网格，壳层行未定义，只看内点）。"""
        return apply_operator(u, self.eps_x, self.eps_y, self.eps_z, self.kbar2, self.h)

    def matvec(self, v):
        return self.apply_full(v * self.mask) * self.mask + jnp.where(self.mask, 0.0, v)

    def rmatvec(self, v):
        # 均匀网格 + 常数度量：物理伴随 = 坐标转置 = 自身（细化稿 §2.1）
        return self.matvec(v)

    def project(self, v):
        return v * self.mask

    def inner(self, u, v):
        """物理内积 c·Σ u v（kT 意义下）。"""
        return metric_constant(self.h) * jnp.sum(u * v)

    def diagonal(self):
        d = jacobi_diagonal(self.eps_x, self.eps_y, self.eps_z, self.kbar2, self.h)
        return jnp.where(self.mask, d, 1.0)

    @property
    def metadata(self) -> dict:
        return {"symmetric": True, "definite": "positive", "nullspace": None,
                "locality": "7-point", "adjoint": "euclidean (uniform grid, constant metric)"}
