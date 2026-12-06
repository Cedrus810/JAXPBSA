"""3.0 M03：P0 的静电能量项（细化稿 §4.2）。

每项给出 ``energy(u, mask, h)``（节点和，未乘度量 c），以及解析的 ``residual``
（−∂energy/∂u 的自然单位形式，内点）与 ``curvature``（线性化时加到 κ̄² 上的对角项）。
能量是唯一参考定义；解析形式与 ``jax.grad`` 的一致性由测试检查（总稿 §4.1）。
Dirichlet 不是能量项：u = g(x) + v，见 ``discrete.compose``。
"""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

from ..pb.nonlinear_ions import _bexp_int, ion_f, ion_fprime
from ..pb.operator import apply_operator
from .discrete import field_energy


@dataclass(frozen=True)
class Source:
    b: jnp.ndarray

    def energy(self, u, mask, h):
        return jnp.sum(jnp.where(mask, self.b * u, 0.0))

    def residual(self, u, mask, h):           # −∂E/∂u 的自然单位: 贡献 −b
        return -self.b * mask

    def curvature(self, u):
        return 0.0


@dataclass(frozen=True)
class Dielectric:
    eps_x: jnp.ndarray
    eps_y: jnp.ndarray
    eps_z: jnp.ndarray

    def energy(self, u, mask, h):
        return -field_energy(u, self.eps_x, self.eps_y, self.eps_z, mask, h)

    def residual(self, u, mask, h):
        zero = jnp.zeros_like(u)
        return apply_operator(u, self.eps_x, self.eps_y, self.eps_z, zero, h) * mask

    def curvature(self, u):
        return 0.0


@dataclass(frozen=True)
class IonicLinear:
    kbar2: jnp.ndarray

    def energy(self, u, mask, h):
        return -0.5 * jnp.sum(jnp.where(mask, self.kbar2 * u * u, 0.0))

    def residual(self, u, mask, h):
        return self.kbar2 * u * mask

    def curvature(self, u):
        return self.kbar2


@dataclass(frozen=True)
class IonicNonlinear:
    """−Σ κ̄² G(u)，G(u) = Σ_j s_j (bexp_int(−q_j u) − 1)；|q u| > U 时一阶延拓
    （``nonlinear_ions._bexp``，U = NPB_U_CLIP；模型标识见 ``PBModel.exp_continuation``）。"""
    kbar2: jnp.ndarray
    ion_q: tuple
    ion_s: tuple

    def energy(self, u, mask, h):
        # 同 2.0 ion_G，但不对 s_j 做 float()：s_j 可以是可导量（离子浓度梯度，Lowered.with_params）。
        # s_j 是 Python 浮点数时结果与 ion_G 相同。
        g = sum(sj * (_bexp_int(-qj * u) - 1.0) for qj, sj in zip(self.ion_q, self.ion_s))
        return -jnp.sum(jnp.where(mask & (self.kbar2 > 0), self.kbar2 * g, 0.0))

    def residual(self, u, mask, h):
        return jnp.where(self.kbar2 > 0, self.kbar2 * ion_f(u, self.ion_q, self.ion_s), 0.0) * mask

    def curvature(self, u):
        return jnp.where(self.kbar2 > 0, self.kbar2 * ion_fprime(u, self.ion_q, self.ion_s), 0.0)
