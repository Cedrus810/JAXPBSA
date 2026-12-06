"""3.0 M11 §0：电荷平衡 + 诱导偶极的统一二次泛函（计划 docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-m11.md）。

F(q, μ) = Σ(χ_i + V_i)q_i + ½Σ η_i q_i²
        + k[ ½Σ_{i≠j} s_ij q_i q_j φ_ij − Σ_{i≠j} s_ij q_i φ′_ij (r̂_ij·μ_j)
             + ½Σ|μ_i|²/α_i − ½Σ_{i≠j} s_ij μ_iᵀ T_ij μ_j − Σ μ_i·E_i ]

r_ij = r_i − r_j，φ(r) = erf(r/σ_ij)/r（σ_ij = √(σ_i²+σ_j²)；damping="none" 时 φ = 1/r），T = ∇∇φ。
单位：Å、e、kcal/mol；χ、V：kcal/mol/e；η：kcal/mol/e²；α：Å³；E：e/Å²；μ：e·Å。
η 是总硬度（含自能），核函数只作用于 i ≠ j。全部块（电荷–电荷、电荷–偶极、偶极–偶极）出自这一个标量，
所以 Hessian 对称、交叉耦合互易（总稿 §8.3）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import erf

from ..constants import COULOMB_K


@dataclass(frozen=True)
class PolModel:
    charges: bool = True
    dipoles: bool = False
    damping: str = "gaussian"  # "gaussian" | "none"：电荷–电荷块（以及未设 dipole_damping 时的偶极块）
    groups: tuple | None = None  # 每个位点的组号（0..G−1）；None = 全部一组
    dipole_damping: str | None = None  # None（同 damping）| "thole"：电荷–偶极与偶极–偶极块用 Thole 指数阻尼
    thole_a: float = 0.39  # Thole 阻尼参数（AMOEBA 常用值）

    def __post_init__(self):
        if self.damping not in ("gaussian", "none"):
            raise ValueError(f"damping 只能是 gaussian/none，得到 {self.damping!r}")
        if self.dipole_damping not in (None, "thole"):
            raise ValueError(f"dipole_damping 只能是 None/thole，得到 {self.dipole_damping!r}")
        if not (self.charges or self.dipoles):
            raise ValueError("charges 与 dipoles 至少开一个")

    def group_ids(self, n):
        return np.zeros(n, np.int32) if self.groups is None else np.asarray(self.groups, np.int32)

    def n_groups(self, n):
        return int(self.group_ids(n).max()) + 1

    def size(self, n):
        return (n if self.charges else 0) + (3 * n if self.dipoles else 0)


class PolParams(NamedTuple):
    chi: jnp.ndarray         # [N] kcal/mol/e
    eta: jnp.ndarray         # [N] kcal/mol/e²
    sigma: jnp.ndarray       # [N] Å
    alpha: jnp.ndarray       # [N] Å³
    v_ext: jnp.ndarray       # [N] kcal/mol/e
    e_ext: jnp.ndarray       # [N,3] e/Å²
    pair_scale: jnp.ndarray  # [N,N] 对缩放（1 = 全部，0 = 排除）

    @classmethod
    def create(cls, n, chi=None, eta=None, sigma=None, alpha=None, v_ext=None, e_ext=None, pair_scale=None,
               dtype=jnp.float64):
        def a(x, shape, default):
            return jnp.broadcast_to(jnp.asarray(default if x is None else x, dtype), shape)
        return cls(a(chi, (n,), 0.0), a(eta, (n,), 1.0), a(sigma, (n,), 1.0), a(alpha, (n,), 1.0),
                   a(v_ext, (n,), 0.0), a(e_ext, (n, 3), 0.0), a(pair_scale, (n, n), 1.0))


def kernel(r, s, damped: bool):
    """φ、φ′、φ″（r > 0）。"""
    if not damped:
        return 1.0 / r, -1.0 / r ** 2, 2.0 / r ** 3
    e = erf(r / s)
    g = 2.0 / (math.sqrt(math.pi) * s) * jnp.exp(-(r / s) ** 2)
    return e / r, (g * r - e) / r ** 2, -2.0 * g / s ** 2 - 2.0 * g / r ** 2 + 2.0 * e / r ** 3


def thole_kernel(r, alpha_i, alpha_j, a):
    """Thole 指数阻尼（AMOEBA 式）的 φ′、φ″。x = a r³/√(α_iα_j)，λ3 = 1 − e^{−x}。

    取 φ′ = −λ3/r²，则 φ″ = (2λ3 − 3x e^{−x})/r³，∇∇φ = (3λ5 r̂r̂ − λ3 I)/r³，λ5 = 1 − (1 + x)e^{−x}，
    即标准 Thole 张量（由 λ5 = λ3 − (r/3)λ3′）。所以电荷–偶极与偶极–偶极块仍由同一个标量泛函给出。
    """
    x = a * r ** 3 / jnp.sqrt(alpha_i * alpha_j)
    ex = jnp.exp(-x)
    lam3 = 1.0 - ex
    return -lam3 / r ** 2, (2.0 * lam3 - 3.0 * x * ex) / r ** 3


def unpack(model: PolModel, z, n):
    q = z[:n] if model.charges else None
    mu = z[(n if model.charges else 0):].reshape(n, 3) if model.dipoles else None
    return q, mu


def pack(model: PolModel, q, mu):
    parts = ([q] if model.charges else []) + ([mu.reshape(-1)] if model.dipoles else [])
    return jnp.concatenate(parts)


def functional(model: PolModel, z, coords, p: PolParams):
    n = coords.shape[0]
    q, mu = unpack(model, z, n)
    d = coords[:, None, :] - coords[None, :, :]
    off = ~jnp.eye(n, dtype=bool)
    r = jnp.sqrt(jnp.where(off, jnp.sum(d * d, -1), 1.0))
    rhat = d / r[..., None]
    s = jnp.sqrt(p.sigma[:, None] ** 2 + p.sigma[None, :] ** 2)
    phi, d1, d2 = kernel(r, s, model.damping == "gaussian")
    w = jnp.where(off, p.pair_scale, 0.0)
    k = COULOMB_K
    f = jnp.zeros((), coords.dtype)
    if model.charges:
        f += jnp.dot(p.chi + p.v_ext, q) + 0.5 * jnp.sum(p.eta * q * q)
        f += 0.5 * k * jnp.sum(w * phi * q[:, None] * q[None, :])
    if model.dipoles:
        if model.dipole_damping == "thole":
            d1, d2 = thole_kernel(r, p.alpha[:, None], p.alpha[None, :], model.thole_a)
        f += k * (0.5 * jnp.sum(jnp.sum(mu * mu, -1) / p.alpha) - jnp.sum(mu * p.e_ext))
        ri_mu_i = jnp.einsum("ijk,ik->ij", rhat, mu)  # r̂_ij·μ_i
        ri_mu_j = jnp.einsum("ijk,jk->ij", rhat, mu)  # r̂_ij·μ_j
        mumu = mu @ mu.T
        tt = d2 * ri_mu_i * ri_mu_j + (d1 / r) * (mumu - ri_mu_i * ri_mu_j)
        f -= 0.5 * k * jnp.sum(w * tt)
        if model.charges:
            f -= k * jnp.sum(w * q[:, None] * d1 * ri_mu_j)
    return f


def diagonal(model: PolModel, p: PolParams):
    """diag K 的解析值（预条件用）：q 块 η，μ 块 k/α。"""
    parts = ([p.eta] if model.charges else []) + ([jnp.repeat(COULOMB_K / p.alpha, 3)] if model.dipoles else [])
    return jnp.concatenate(parts)


def gradient_fn(model: PolModel):
    return jax.grad(lambda z, c, p: functional(model, z, c, p))


def external_field(sites, src_coords, src_q):
    """固定点电荷在位点处的势 V（kcal/mol/e）与场 E（e/Å²）。"""
    d = jnp.asarray(sites)[:, None, :] - jnp.asarray(src_coords)[None, :, :]
    r = jnp.linalg.norm(d, axis=-1)
    v = COULOMB_K * jnp.sum(src_q[None, :] / r, -1)
    e = jnp.sum(src_q[None, :, None] * d / r[..., None] ** 3, 1)
    return v, e
