"""APBS `bcfl sdh` 与 `bcfl mdh` 的 Dirichlet 壳层值 (2.0 Phase 3 Task 3.5)。

现有 operator.dh_boundary_values (单中心、只用净电荷, MM/PBSA 路径在用) 不动; 这里是新的函数。
单位: 势 kT/e, 长度 Å。`lb` 是真空 Bjerrum 长度 —— JAXPBSA 常数取 BJERRUM_VAC; 与 APBS 逐位比较时
传 APBS 常数 (e²/(4πε₀kT)·1e10 ≈ 560.46 Å)。

公式照搬快照 src/mg/vpmg.c:
  * sdh: bcfl_sdh + multipolebc —— 以 alist 坐标范围中点为心 (valist.c:908), 半径 max(|x−c|+r)
    (vpbe.c:345-374); 单极、偶极、无迹四极 (1.5·(r_a r_b − δ_ab tr/3), 再 /3), 各阶乘球腔解析因子。
  * mdh: bcflnew —— Σ_i lb/ε_w · q_i/d · e^{−κ(d−r_i)}/(1+κ r_i)。
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ..constants import BJERRUM_VAC

_VSMALL = 1e-9


def apbs_solute_center_radius(coords, radii):
    """(中心, 半径): 中心 = 坐标范围中点 (Valist center), 半径 = max(|x − c| + r) (Vpbe soluteRadius)。"""
    c = jnp.asarray(coords)
    center = 0.5 * (c.min(axis=0) + c.max(axis=0))
    # 安全范数：原子与中心重合（单原子体系必然如此）时 norm 在 0 处的导数是 NaN，会让坐标力全为 NaN
    # （2026-12-05 3.0 整体收口实测，单离子 sdh）。取值逐位不变，重合处导数取 0（单原子时 |x−c| ≡ 0）。
    s = jnp.sum((c - center) ** 2, axis=1)
    dist = jnp.where(s > 0, jnp.sqrt(jnp.where(s > 0, s, 1.0)), 0.0)
    radius = jnp.max(dist + jnp.asarray(radii))
    return center, radius


def _multipole_tensor(r, kappa, eps_p, eps_w, rad):
    """multipolebc: 单极/偶极/四极与缩并无关的径向因子 (t0, t1, t2)。kappa 是静态 Python 数。"""
    eps_r = eps_w / eps_p
    t0 = (1.0 / eps_w) / r
    t1 = (1.0 / eps_w) * (-1.0) / r ** 3
    t2 = (1.0 / eps_w) * 3.0 / r ** 5
    if kappa < _VSMALL:
        return t0, (3.0 * eps_r) / (1.0 + 2.0 * eps_r) * t1, (5.0 * eps_r) / (2.0 + 3.0 * eps_r) * t2
    ka, kr = kappa * rad, kappa * r
    e = jnp.exp(ka - kr)
    t0 = e / (1.0 + ka) * t0
    t1 = 3.0 * eps_r * e * (1.0 + kr) * t1 / (1.0 + ka + eps_r * (2.0 + 2.0 * ka + ka * ka))
    t2 = (5.0 * eps_r * e * (3.0 + 3.0 * kr + kr * kr) * t2
          / (6.0 + 6.0 * ka + 2.0 * ka * ka + eps_r * (9.0 + 9.0 * ka + 4.0 * ka * ka + ka ** 3)))
    return t0, t1, t2


def sdh_boundary_values(shell_xyz, coords, q, radii, eps_p: float, eps_w: float, kappa: float,
                        lb: float = BJERRUM_VAC):
    """APBS `bcfl sdh`: 单球 Debye–Hückel, 含单极、偶极与无迹四极。返回 [S] 壳层势 (kT/e)。"""
    center, size = apbs_solute_center_radius(coords, radii)
    d = jnp.asarray(coords) - center
    charge = jnp.sum(q)
    dip = jnp.sum(d * q[:, None], axis=0)
    outer = d[:, :, None] * d[:, None, :] * q[:, None, None]          # [N,3,3]
    tr = (outer[:, 0, 0] + outer[:, 1, 1] + outer[:, 2, 2]) / 3.0
    # eye 跟随输入 dtype：不带 dtype 时 x64 下为 fp64，会把 fp32 路径整体提升（2026-12-05 整体收口）
    quad = jnp.sum(1.5 * (outer - tr[:, None, None] * jnp.eye(3, dtype=d.dtype)), axis=0) / 3.0
    xr = shell_xyz - center
    dist = jnp.sqrt(jnp.sum(xr * xr, axis=1))
    t0, t1, t2 = _multipole_tensor(dist, kappa, eps_p, eps_w, size)
    quad_term = jnp.einsum("sa,ab,sb->s", xr, quad, xr)
    return lb * charge * t0 - lb * (xr @ dip) * t1 + lb * quad_term * t2


def mdh_boundary_values(shell_xyz, coords, q, radii, eps_w: float, kappa: float,
                        lb: float = BJERRUM_VAC, atom_block: int = 128):
    """APBS `bcfl mdh`: 逐原子 Debye–Hückel 求和。原子方向分块 (同 operator.coulomb_boundary_values)。"""
    s, n = shell_xyz.shape[0], coords.shape[0]
    nb = -(-n // atom_block)
    pad = nb * atom_block - n
    c_pad = jnp.concatenate([coords, jnp.repeat(coords[:1], pad, axis=0)], axis=0)
    q_pad = jnp.concatenate([q, jnp.zeros((pad,), q.dtype)], axis=0)
    r_pad = jnp.concatenate([radii, jnp.zeros((pad,), radii.dtype)], axis=0)

    def body(i, acc):
        cb = jax.lax.dynamic_slice(c_pad, (i * atom_block, 0), (atom_block, 3))
        qb = jax.lax.dynamic_slice(q_pad, (i * atom_block,), (atom_block,))
        rb = jax.lax.dynamic_slice(r_pad, (i * atom_block,), (atom_block,))
        d = jnp.sqrt(((shell_xyz[:, None, :] - cb[None, :, :]) ** 2).sum(-1))
        term = qb[None, :] / jnp.maximum(d, 1e-8)
        if kappa > _VSMALL:
            term = term * jnp.exp(-kappa * (d - rb[None, :])) / (1.0 + kappa * rb[None, :])
        return acc + term.sum(-1)

    acc = jax.lax.fori_loop(0, nb, body, jnp.zeros(s, shell_xyz.dtype))
    return lb * acc / eps_w


def apbs_lb() -> float:
    """APBS 常数下的真空 Bjerrum 长度 e²/(4πε₀k_BT)·1e10 Å (generic/vunit.h, 298.15 K)。"""
    ec, eps0, kb = 1.6021773e-19, 8.8541878e-12, 1.3806581e-23
    return float(ec * ec / (4 * np.pi * eps0 * kb * 298.15) * 1.0e10)
