"""APBS 3.4.1 静电力三分量 qf / db / ib 的主机端参照 (计划
docs/superpowers/plans/2026-12-03-jaxpbsa-2-0-calcforce.md Task C1)。

照抄快照 src/mg/vpmg.c:
  qf  qfForceSpline2 (6229-6340)、qfForceSpline4 (6341-6457)
  db  Vpmg_dbForce (5793-6047)
  ib  Vpmg_ibForce (5629-5791), 只实现 LPBE 分支
与 src/generic/vacc.c Vacc_splineAccGradAtomNorm (338-397) / Norm4 (1049-1140)。
输入是给定的电势 u (kT/e) 与 JAX 布局的面介电 / 离子可及度; 输出 APBS 内部单位 kT/Å
(APBS 打印时再乘 kT 换成 kJ/mol/Å)。主机端 numpy fp64, 原子内对网格块向量化,
求和次序与 C 不同 (只差舍入)。APBS 中会触发 VASSERT 中止的情形改为抛 ValueError。
"""
from __future__ import annotations

import math

import numpy as np

from ..pb.grid import GridSpec

VSMALL = 1e-9       # MALOC (surface_mol.py 同值)
VPMGSMALL = 1e-12   # vhal.h:459


def _spline_weights(order):
    """B-spline 权重及导数: 复用 pb/charges.py 中与 APBS bspline2/4、dbspline2/4 一致的实现
    (3.7 对拍、4.2 节点导数修复时已核对)。"""
    import jax.numpy as jnp
    from ..pb import charges
    if order == 2:
        f, df = charges._bspline2_weight, charges._bspline2_derivative
    else:
        f, df = charges._bspline4_weight, charges._bspline4_derivative
    return (lambda x: np.asarray(f(jnp.asarray(x, jnp.float64)), np.float64),
            lambda x: np.asarray(df(jnp.asarray(x, jnp.float64)), np.float64))


def qf_force(u, coords, q, grid: GridSpec, order: int) -> np.ndarray:
    """qfForceSpline2 / qfForceSpline4: F = q·Σ dB·B·B·u/h (不乘 ½)。盒边 order/2·h 内的原子为 0。"""
    if order not in (2, 4):
        raise ValueError("qf 参照只实现 chgm spl2/spl4")
    u = np.asarray(u, np.float64)
    h = float(grid.h)
    n = grid.shape
    xmin = np.asarray(grid.origin, np.float64)
    xmax = xmin + (np.asarray(n) - 1) * h
    reach = 1 if order == 2 else 2
    shift = 1.5 if order == 2 else 2.5   # VFCHI / VFCHI4
    w, dw = _spline_weights(order)
    out = np.zeros((len(q), 3))
    for a, (apos, c) in enumerate(zip(np.asarray(coords, np.float64), np.asarray(q, np.float64))):
        if np.any(apos <= xmin + reach * h) or np.any(apos >= xmax - reach * h):
            continue
        f = (apos - xmin) / h
        rng = [np.arange(max(int(math.floor(f[d])) - reach, 0),
                         min(int(math.ceil(f[d])) + reach, n[d] - 1) + 1) for d in range(3)]
        chi = [shift + rng[d] - f[d] for d in range(3)]
        m = [w(x) for x in chi]
        dm = [dw(x) for x in chi]
        blk = u[np.ix_(*rng)]
        ex = np.einsum("ijk,i,j,k->", blk, dm[0], m[1], m[2]) / h
        ey = np.einsum("ijk,i,j,k->", blk, m[0], dm[1], m[2]) / h
        ez = np.einsum("ijk,i,j,k->", blk, m[0], m[1], dm[2]) / h
        out[a] = c * np.array([ex, ey, ez])
    return out


def grad_norm(order, pts, apos, arad, win, infrad):
    """Vacc_splineAccGradAtomNorm(4): ∂ ln s_a / ∂x_a, pts [...,3]。"""
    g = np.zeros(pts.shape)
    if not arad > 0.0:
        return g
    R = arad + infrad
    diff = pts - apos
    dist = np.sqrt((diff * diff).sum(-1))
    inside = ~((dist < R - win) | (dist > R + win)
               | (np.abs(dist - (R - win)) < VSMALL) | (np.abs(dist - (R + win)) < VSMALL))
    if not inside.any():
        return g
    d = dist[inside]
    if order == 2:
        w2i, w3i = 1.0 / (win * win), 1.0 / (win * win * win)
        sm = d - R + win
        sm2 = sm * sm
        chi = 0.75 * sm2 * w2i - 0.25 * sm * sm2 * w3i
        my = 1.5 * sm * w2i - 0.75 * sm2 * w3i
        ok = np.ones_like(d, bool)
    else:
        from .surface_spline import spline4_coeffs
        c = spline4_coeffs(R - win, R + win)
        s2 = d * d
        s3 = s2 * d
        s4 = s3 * d
        s5 = s4 * d
        s6 = s5 * d
        s7 = s6 * d
        chi = c[0] + c[1] * d + c[2] * s2 + c[3] * s3 + c[4] * s4 + c[5] * s5 + c[6] * s6 + c[7] * s7
        my = (c[1] + 2.0 * c[2] * d + 3.0 * c[3] * s2 + 4.0 * c[4] * s3
              + 5.0 * c[5] * s4 + 6.0 * c[6] * s5 + 7.0 * c[7] * s6)
        ok = chi > 0.0                       # chi ≤ 0: 梯度 0 (vacc.c "round off")
        chi = np.where(chi > 1.0, 1.0, chi)  # chi > 1: 截为 1, mygrad 不截
    gi = np.zeros((d.size, 3))
    gi[ok] = -(my[ok] / chi[ok])[:, None] * (diff[inside][ok] / d[ok][:, None])
    g[inside] = gi
    return g


def ib_force(u, access, coords, radii, grid: GridSpec, srfm_order, swin, irad, zkappa2, zmagic):
    """Vpmg_ibForce, LPBE: F = ½h³/zmagic · Σ zkappa2·u²·κ·∇ln s (R+irad+w 球内节点)。"""
    out = np.zeros((len(radii), 3))
    if zkappa2 < VPMGSMALL:
        return out
    u = np.asarray(u, np.float64)
    kap = np.asarray(access, np.float64)
    h = float(grid.h)
    n = grid.shape
    xmin = np.asarray(grid.origin, np.float64)
    xmax = xmin + (np.asarray(n) - 1) * h
    for a, (apos, arad) in enumerate(zip(np.asarray(coords, np.float64), np.asarray(radii, np.float64))):
        if np.any(apos <= xmin) or np.any(apos >= xmax):
            continue
        pos = apos - xmin
        rtot = irad + arad + swin
        dd = rtot + 0.5 * h
        rng = [np.arange(max(0, int(math.ceil((pos[d] - dd) / h))),
                         min(n[d] - 1, int(math.floor((pos[d] + dd) / h))) + 1) for d in range(3)]
        I, J, K = np.meshgrid(*rng, indexing="ij")
        d2 = (K * h - pos[2]) ** 2 + (pos[1] - h * J) ** 2 + (pos[0] - h * I) ** 2
        sel = d2 <= rtot * rtot
        gpos = np.stack([I[sel] * h + xmin[0], J[sel] * h + xmin[1], K[sel] * h + xmin[2]], -1)
        tg = grad_norm(srfm_order, gpos, apos, arad, swin, irad)
        fmag = u[I[sel], J[sel], K[sel]] ** 2 * kap[I[sel], J[sel], K[sel]]
        out[a] = (zkappa2 * fmag[:, None] * tg).sum(0) * 0.5 * h ** 3 / zmagic
    return out


def db_force(u, eps_x, eps_y, eps_z, coords, radii, grid: GridSpec, srfm_order, swin, srad,
             pdie, sdie, zmagic):
    """Vpmg_dbForce: −h³·Δε·½/zmagic · Σ_节点 u·Σ_6面 H·∇ln s·(u_nb − u)/h²。

    eps_* 为 JAX 布局 (x 面 [nx-1,ny,nz] …)。原子到盒面 ≤ R+w+srad 时为 0 (APBS 警告);
    索引碰到 0 或 n−1 时 APBS 返回 0 → VASSERT 中止, 这里抛 ValueError。"""
    out = np.zeros((len(radii), 3))
    if abs(pdie - sdie) < VPMGSMALL:
        return out
    u = np.asarray(u, np.float64)
    E = [np.asarray(e, np.float64) for e in (eps_x, eps_y, eps_z)]
    deps = sdie - pdie
    h = float(grid.h)
    n = grid.shape
    xmin = np.asarray(grid.origin, np.float64)
    xmax = xmin + (np.asarray(n) - 1) * h
    for a, (apos, arad) in enumerate(zip(np.asarray(coords, np.float64), np.asarray(radii, np.float64))):
        rtot = arad + swin + srad
        if np.any(apos <= xmin + rtot) or np.any(apos >= xmax - rtot):
            continue
        pos = apos - xmin
        lo = [int(math.floor((pos[d] - rtot) / h)) for d in range(3)]
        hi = [int(math.ceil((pos[d] + rtot) / h)) for d in range(3)]
        if any(lo[d] < 1 or hi[d] > n[d] - 2 for d in range(3)):
            raise ValueError(f"Vpmg_dbForce: 原子 {a} 的积分范围触到网格边界 (APBS 在此 VASSERT 中止)")
        I, J, K = np.meshgrid(*[np.arange(lo[d], hi[d] + 1) for d in range(3)], indexing="ij")
        node = np.stack([I, J, K], -1).astype(np.float64)
        u0 = u[I, J, K]
        tgrad = np.zeros(I.shape + (3,))
        for axis in range(3):
            for sgn in (+1, -1):
                fidx = [I, J, K]
                nb = [I, J, K]
                if sgn > 0:
                    nb[axis] = nb[axis] + 1          # face i+½ = eps[i]
                else:
                    fidx = list(fidx)
                    fidx[axis] = fidx[axis] - 1      # face i−½ = eps[i−1]
                    nb[axis] = nb[axis] - 1
                fpos = node.copy()
                fpos[..., axis] += 0.5 * sgn
                gpos = fpos * h + xmin
                H = (E[axis][tuple(fidx)] - pdie) / deps
                dH = grad_norm(srfm_order, gpos, apos, arad, swin, 0.0) * H[..., None]
                tgrad += dH * ((u[tuple(nb)] - u0) / (h * h))[..., None]
        out[a] = -(u0[..., None] * tgrad).sum((0, 1, 2)) * h ** 3 * deps * 0.5 / zmagic
    return out
