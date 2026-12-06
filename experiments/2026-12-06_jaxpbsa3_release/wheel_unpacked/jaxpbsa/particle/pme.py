"""3.0 M10 §3：光滑 PME（Essmann et al. 1995）与实空间邻居表。

- FFT 形状 mesh、B 样条阶数 order、α、实空间截断 cutoff 为静态量；box 为动态输入。固定 FFT 形状下
  能量对坐标、电荷、晶胞都可微（jax 自动微分穿过 B 样条撒点与 FFT，不手写电场回插）；换网格是离散事件。
- 撒点：格点 k = ⌊u⌋ − j（j = 0..p−1，取模 K），权重 M_p(t + j)，u = K·s，t = u − ⌊u⌋。
- 倒空间：E = k/(2πV) Σ_{m≠0} exp(−π²|m̃|²/α²)/|m̃|² · B(m) |F(Q)(m)|²，B = Π|b_i(m_i)|²。
- 实空间：最小像 + 固定容量邻居表；容量溢出只报告（`overflow`），不拦运行。
- 截断处能量跳变 ≤ k·max q²·erfc(α r_c)/r_c，作为 `cutoff_jump_bound` 报告。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import erfc

from ..constants import COULOMB_K
from .cell import Exclusions, min_image, perpendicular_widths, volume
from .ewald import common_terms


def _cardinal_bspline(n, x):
    """基数 B 样条 M_n(x)，支撑 [0, n]；递推求值（各段为多项式，自动微分逐段精确）。"""
    if n == 2:
        return jnp.where((x >= 0) & (x < 1), x, jnp.where((x >= 1) & (x < 2), 2.0 - x, 0.0))
    return (x * _cardinal_bspline(n - 1, x) + (n - x) * _cardinal_bspline(n - 1, x - 1.0)) / (n - 1)


def _cardinal_bspline_np(n, x):
    if n == 2:
        return np.where((x >= 0) & (x < 1), x, np.where((x >= 1) & (x < 2), 2.0 - x, 0.0))
    return (x * _cardinal_bspline_np(n - 1, x) + (n - x) * _cardinal_bspline_np(n - 1, x - 1.0)) / (n - 1)


def _bspline_moduli(k: int, p: int) -> np.ndarray:
    """|b(m)|²，m = 0..K−1 的 FFT 序。分母为零处（奇数阶 m = K/2）置 0。"""
    knots = np.arange(p - 1)  # k = 0..p−2
    mp = _cardinal_bspline_np(p, knots + 1.0)
    m = np.arange(k)
    den = np.abs(np.exp(2j * np.pi * np.outer(m, knots) / k) @ mp) ** 2
    return np.where(den > 1e-10, 1.0 / np.where(den > 1e-10, den, 1.0), 0.0)


def neighbor_pairs(coords, box, cutoff, capacity: int, block: int = 256):
    """i < j 且最小像距离 < cutoff 的对（稠密 O(N²) 构建，按行分块算距离）。

    返回 (pairs [capacity,2], n_pairs, overflow)。overflow = n_pairs > capacity：只报告，结果仍返回
    （超出部分被截掉，能量缺项）。cutoff 加上 skin 即可在坐标小幅移动后复用。
    """
    coords, box = jnp.asarray(coords), jnp.asarray(box)
    n = coords.shape[0]
    nb = -(-n // block)
    pad = nb * block - n
    idx = jnp.concatenate([jnp.arange(n), jnp.full((pad,), -1)]).reshape(nb, block)

    def row(ids):
        ii = jnp.where(ids >= 0, ids, 0)
        d = min_image(coords[None, :, :] - coords[ii][:, None, :], box)
        r2 = jnp.sum(d * d, -1)
        return (ids[:, None] >= 0) & (ii[:, None] < jnp.arange(n)[None, :]) & (r2 < cutoff ** 2)

    mask = jax.lax.map(row, idx).reshape(nb * block, n)[:n]
    n_pairs = jnp.sum(mask)
    i, j = jnp.nonzero(mask, size=capacity, fill_value=0)
    return jnp.stack([i, j], 1), n_pairs, n_pairs > capacity


def cell_neighbor_pairs(coords, box, cutoff, capacity: int, cell_capacity: int | None = None):
    """单元格邻居表：按分数坐标分格，只在相邻 27 格里找 i < j、最小像距离 < cutoff 的对（O(N)）。

    格数 n_c = ⌊w_i/cutoff⌋（w_i 为垂直宽度）按**具体的** box 在 Python 里算（决定静态形状），所以 box 不能是
    jit 里的 traced 值。每格最多 cell_capacity 个原子；不给时按当前坐标最拥挤格子的人数 × 1.25 + 8 取
    （要求 coords 是具体值；jit 里必须显式给）。返回 (pairs [capacity,2], n_pairs, overflow)，overflow =
    对数超容量 | 某格超容量 | 某方向格数 < 3（相邻 27 格会重复，结果不可信）。只报告，不拦运行。
    与稠密 ``neighbor_pairs`` 的对集合一致（容量足够、各方向格数 ≥ 3 时）。
    """
    coords = jnp.asarray(coords)
    box_np = np.asarray(box, float)
    w = 1.0 / np.linalg.norm(np.linalg.inv(box_np).T, axis=1)
    nc = np.maximum(np.floor(w / cutoff).astype(int), 1)
    too_few = bool(np.any(nc < 3))
    n = coords.shape[0]
    box = jnp.asarray(box_np, coords.dtype)
    s = coords @ jnp.linalg.inv(box)
    s = s - jnp.floor(s)
    ci = jnp.minimum((s * jnp.asarray(nc)).astype(jnp.int32), jnp.asarray(nc - 1))
    ncell = int(np.prod(nc))
    flat = (ci[:, 0] * nc[1] + ci[:, 1]) * nc[2] + ci[:, 2]
    order = jnp.argsort(flat)
    fs = flat[order]
    start = jnp.searchsorted(fs, jnp.arange(ncell))
    count = jnp.searchsorted(fs, jnp.arange(ncell), side="right") - start
    if cell_capacity is None:
        cell_capacity = int(np.max(np.asarray(count)) * 1.25) + 8
    cell_over = jnp.max(count) > cell_capacity
    slot = jnp.arange(cell_capacity)
    tab_idx = start[:, None] + slot[None, :]
    table = jnp.where(slot[None, :] < count[:, None], order[jnp.minimum(tab_idx, n - 1)], -1)  # [ncell, M]
    sh = np.array([[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)])
    nb = (ci[:, None, :] + jnp.asarray(sh)[None]) % jnp.asarray(nc)  # [N,27,3]
    nb_flat = (nb[..., 0] * nc[1] + nb[..., 1]) * nc[2] + nb[..., 2]
    cand = table[nb_flat].reshape(n, -1)  # [N, 27M]
    ii = jnp.arange(n)[:, None]
    jj = jnp.where(cand >= 0, cand, 0)
    d = min_image(coords[jj] - coords[ii], box)
    r2 = jnp.sum(d * d, -1)
    mask = (cand >= 0) & (jj > ii) & (r2 < cutoff ** 2)
    n_pairs = jnp.sum(mask)
    i_idx, k_idx = jnp.nonzero(mask, size=capacity, fill_value=0)
    pairs = jnp.stack([i_idx, cand[i_idx, k_idx]], 1)
    pairs = jnp.where(pairs < 0, 0, pairs)
    return pairs, n_pairs, (n_pairs > capacity) | cell_over | too_few


@dataclass(frozen=True)
class PME:
    mesh: tuple[int, int, int]
    alpha: float  # Å⁻¹
    cutoff: float  # Å
    order: int = 6
    capacity: int = 0  # 0：按 N(N−1)/2 取满
    eps: float = 1.0
    surface_eps: float | None = None  # None = tin-foil

    def __post_init__(self):
        object.__setattr__(self, "_bmod", tuple(_bspline_moduli(k, self.order) for k in self.mesh))

    # ---------- 倒空间 ----------
    def recip(self, coords, q, box):
        p, mesh = self.order, self.mesh
        kvec = jnp.asarray(mesh, coords.dtype)
        u = (coords @ jnp.linalg.inv(box)) * kvec  # [N,3]
        base = jnp.floor(u)
        t = u - base
        j = jnp.arange(p, dtype=coords.dtype)
        w = _cardinal_bspline(p, t[:, :, None] + j[None, None, :])  # [N,3,p]
        gi = (base.astype(jnp.int32)[:, :, None] - jnp.arange(p)[None, None, :]) % jnp.asarray(mesh)[None, :, None]
        wq = q[:, None, None, None] * w[:, 0, :, None, None] * w[:, 1, None, :, None] * w[:, 2, None, None, :]
        ix = jnp.broadcast_to(gi[:, 0, :, None, None], wq.shape)
        iy = jnp.broadcast_to(gi[:, 1, None, :, None], wq.shape)
        iz = jnp.broadcast_to(gi[:, 2, None, None, :], wq.shape)
        grid = jnp.zeros(mesh, coords.dtype).at[ix, iy, iz].add(wq)
        f = jnp.fft.fftn(grid)

        ms = [jnp.asarray(np.where(np.arange(k) <= k // 2, np.arange(k), np.arange(k) - k), coords.dtype) for k in mesh]
        mm = jnp.stack(jnp.meshgrid(*ms, indexing="ij"), -1)  # [K1,K2,K3,3]
        mt = mm @ jnp.linalg.inv(box).T
        m2 = jnp.sum(mt * mt, -1)
        zero = m2 == 0
        m2s = jnp.where(zero, 1.0, m2)
        b0, b1, b2 = (jnp.asarray(b, coords.dtype) for b in self._bmod)
        bmod = b0[:, None, None] * b1[None, :, None] * b2[None, None, :]
        kern = jnp.where(zero, 0.0, jnp.exp(-(jnp.pi ** 2) * m2s / self.alpha ** 2) / m2s * bmod)
        return jnp.sum(kern * (f.real ** 2 + f.imag ** 2)) / (2 * jnp.pi * volume(box))

    # ---------- 实空间 ----------
    def real(self, coords, q, box, pairs, n_pairs):
        i, j = pairs[:, 0], pairs[:, 1]
        valid = jnp.arange(pairs.shape[0]) < n_pairs
        d = min_image(coords[j] - coords[i], box)
        r2 = jnp.sum(d * d, -1)
        inside = valid & (r2 < self.cutoff ** 2) & (r2 > 0)  # 重合位点（如 padding 槽位）不计
        r = jnp.sqrt(jnp.where(inside, r2, 1.0))
        return jnp.sum(jnp.where(inside, q[i] * q[j] * erfc(self.alpha * r) / r, 0.0))

    def neighbor_pairs(self, coords, box, skin: float = 0.0):
        n = coords.shape[0]
        cap = self.capacity or max(n * (n - 1) // 2, 1)
        return neighbor_pairs(coords, box, self.cutoff + skin, cap)

    def energy(self, coords, q, box, exclusions: Exclusions | None = None, nlist=None):
        """各项能量（kcal/mol）与标志。nlist=None 时在内部按当前坐标建表（无 skin）。"""
        coords, box = jnp.asarray(coords), jnp.asarray(box)
        q = jnp.asarray(q, coords.dtype)
        pairs, n_pairs, overflow = self.neighbor_pairs(coords, box) if nlist is None else nlist
        kc = COULOMB_K / self.eps
        e_self, e_bg, e_surf, e_excl = common_terms(coords, q, box, self.alpha, exclusions, self.surface_eps)
        terms = {"real": self.real(coords, q, box, pairs, n_pairs), "recip": self.recip(coords, q, box),
                 "self": e_self, "background": e_bg, "surface": e_surf, "exclusion": e_excl}
        out = {k: kc * x for k, x in terms.items()}
        out["energy"] = sum(out[k] for k in terms)
        out["overflow"] = overflow
        out["n_pairs"] = n_pairs
        out["cutoff_ok"] = self.cutoff <= 0.5 * jnp.min(perpendicular_widths(box))
        out["cutoff_jump_bound"] = kc * jnp.max(q * q) * math.erfc(self.alpha * self.cutoff) / self.cutoff
        return out


def cell_gradient(energy_fn, coords, box):
    """晶胞导数（总稿 §8.1）。energy_fn(coords, box) -> 标量。

    返回：
    - dE_dbox_frac：分数坐标固定（原子随晶胞仿射变形）时 ∂E/∂box；
    - dE_dbox_cart：笛卡尔坐标固定时 ∂E/∂box；
    - strain_derivative = boxᵀ · dE_dbox_frac = ∂E/∂ε（box → box(I+ε)，r → r(I+ε)）；
      压强 P = −tr(∂E/∂ε)/(3V)，库仑 −1 次齐次时 tr = −E（截断误差内）。
    """
    coords, box = jnp.asarray(coords), jnp.asarray(box)
    s = coords @ jnp.linalg.inv(box)
    g_frac = jax.grad(lambda b: energy_fn(s @ b, b))(box)
    g_cart = jax.grad(lambda b: energy_fn(coords, b))(box)
    return {"dE_dbox_frac": g_frac, "dE_dbox_cart": g_cart, "strain_derivative": box.T @ g_frac}
