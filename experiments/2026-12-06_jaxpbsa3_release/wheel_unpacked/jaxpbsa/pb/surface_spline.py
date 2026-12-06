"""可微的 APBS `srfm spl2` / `srfm spl4` 表面 (2.0 Phase 4.4 Task B, 计划
docs/superpowers/plans/2026-12-03-jaxpbsa-2-0-srfm-spline.md)。

单原子特征函数与 apbs/surface_spline.py (APBS 逐位复现, 主机端 numpy) 相同:
- spl2 (vpmg.c fillcoCoefSpline): d ≤ max(0,R−w) → 0; d ≥ R+w → 1; 之间
  sm = d − R + w, s = 0.75·sm²/w² − 0.25·sm³/w³ (两端一阶导为 0, 表面 C¹)。
- spl4 (vpmg.c fillcoCoefSpline4): 同区间上的七次多项式 (b = R−w, e = R+w), 截断到 [0,1] (C³)。
离子可及度用 R + irad。面介电 ε = (ε_out − ε_in)·s + ε_in, κ̄² = ε_out·κ²·access
(与现有 gaussian 路径的 κ̄² 口径相同)。

与主机端 APBS 复现的差别 (有意):
1. 连乘在 log 空间 scatter-add (同 surface.gaussian_density), 落在内核 (s = 0) 的另计数,
   计数 > 0 的点精确为 0 —— 反向传播只需 scatter-add。舍入与逐次连乘不同, 不逐位相等。
2. 不复现 APBS 的 VPMGSMALL (1e-12) 跳过: 那只改变已 < 1e-12 的点, 对 ε 的影响
   ≤ 1e-12·(ε_out − ε_in)。
3. 盒外原子 (任一轴 ≤ 盒下界或 ≥ 盒上界) 与 R ≤ 1e-12 的原子不参与, 同 APBS。
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from .grid import GridSpec
from .surface import ball_offsets

VPMGSMALL = 1e-12


def spline_offsets(r_max: float, swin: float, irad: float, h: float) -> jnp.ndarray:
    """静态 stencil: 覆盖 max(R+irad, R)+w, 加上最近节点舍入 (√3/2·h) 与面半格 (h/2)。"""
    return ball_offsets(float(r_max) + max(float(irad), 0.0) + float(swin) + 1.5 * h, h)


def _poly7_coeffs(b, e):
    """apbs/surface_spline.spline4_coeffs 的 jnp 版 (同式)。b、e: [N]。"""
    e2 = e * e
    e3 = e2 * e
    e4 = e3 * e
    e5 = e4 * e
    e6 = e5 * e
    e7 = e6 * e
    b2 = b * b
    b3 = b2 * b
    b4 = b3 * b
    b5 = b4 * b
    b6 = b5 * b
    b7 = b6 * b
    denom = (e7 - 7.0 * b * e6 + 21.0 * b2 * e5 - 35.0 * e4 * b3
             + 35.0 * e3 * b4 - 21.0 * b5 * e2 + 7.0 * e * b6 - b7)
    return jnp.stack([b4 * (35.0 * e3 - 21.0 * b * e2 + 7 * e * b2 - b3) / denom,
                      -140.0 * b3 * e3 / denom,
                      210.0 * e2 * b2 * (e + b) / denom,
                      -140.0 * e * b * (e2 + 3.0 * b * e + b2) / denom,
                      35.0 * (e3 + 9.0 * b * e2 + 9.0 * e * b2 + b3) / denom,
                      -84.0 * (e2 + 3.0 * b * e + b2) / denom,
                      70.0 * (e + b) / denom,
                      -20.0 / denom], axis=-1)


def _char(d2, rad, w, order):
    """单原子特征函数 s(d) 与“落在内核”标志。d2: [N,K]; rad: [N] (R 或 R+irad)。"""
    rad = rad[:, None]
    outer = rad + w
    inner = jnp.maximum(0.0, rad - w)
    band = (d2 > inner * inner) & (d2 < outer * outer)
    core = d2 <= inner * inner
    d = jnp.sqrt(jnp.where(band, d2, 1.0))  # 只在过渡带内求导, 避开 d = 0
    if order == 2:
        sm = d - rad + w
        v = 0.75 * sm * sm / (w * w) - 0.25 * sm * sm * sm / (w * w * w)
    else:
        c = _poly7_coeffs(rad[:, 0] - w, rad[:, 0] + w)[:, None, :]  # [N,1,8]
        # 与 APBS 同样按幂和求值 (单项式基有抵消, 实测 p(e)−1 ≈ 4e-10, 所以 APBS 截断到 [0,1])
        p = d * d
        v = c[..., 0] + c[..., 1] * d + c[..., 2] * p
        for k in range(3, 8):
            p = p * d
            v = v + c[..., k] * p
        v = jnp.clip(v, 0.0, 1.0)
    s = jnp.where(band, v, jnp.where(core, 0.0, 1.0))
    return s, core | (band & (v <= 0.0))


def _product_map(shape, idx, s, zero, live, dt):
    """Π s 在 log 空间 scatter-add; 有任一因子为 0 (zero) 的点精确为 0。"""
    n = jnp.asarray(shape)
    pos = live & ~zero
    lg = jnp.where(pos, jnp.log(jnp.where(pos & (s > 0), s, 1.0)), 0.0)
    nz = jnp.where(live & zero, 1.0, 0.0).astype(dt)
    idx = jnp.clip(idx, 0, n - 1)
    at = (idx[..., 0], idx[..., 1], idx[..., 2])
    acc = jnp.zeros(shape, dt).at[at].add(lg)
    cnt = jnp.zeros(shape, dt).at[at].add(nz)
    return jnp.where(cnt > 0, 0.0, jnp.exp(acc))


def spline_accessibility(coords, radii, grid: GridSpec, swin: float, irad: float, order: int,
                         offsets) -> dict:
    """返回 JAX 布局的 s_x [nx-1,ny,nz]、s_y、s_z (面) 与离子可及度 access [nx,ny,nz]。"""
    if order not in (2, 4):
        raise ValueError(f"order 必须是 2 (spl2) 或 4 (spl4), 得到 {order!r}")
    dt = coords.dtype
    h = grid.h
    origin = jnp.asarray(grid.origin, dt)
    shape = tuple(grid.shape)
    n = jnp.asarray(shape)
    upper = origin + (n - 1).astype(dt) * h
    on_mesh = jnp.all((coords > origin) & (coords < upper), axis=1) & (radii > VPMGSMALL)
    cell = jnp.rint((coords - origin) / h).astype(jnp.int32)
    cand = cell[:, None, :] + offsets[None, :, :]                     # [N,K,3]
    nodes = origin + cand.astype(dt) * h
    out = {}
    # 节点: 离子可及度
    d2 = ((coords[:, None, :] - nodes) ** 2).sum(-1)
    s, zero = _char(d2, radii + irad, swin, order)
    live = on_mesh[:, None] & jnp.all((cand >= 0) & (cand < n), axis=-1)
    out["access"] = _product_map(shape, cand, s, zero, live, dt)
    # 三个方向的面: 面 (i+½) 在节点 i 与 i+1 之间, JAX 布局去掉最外一层
    for axis, key in enumerate(("s_x", "s_y", "s_z")):
        shift = jnp.zeros(3, dt).at[axis].set(0.5 * h)
        d2 = ((coords[:, None, :] - (nodes + shift)) ** 2).sum(-1)
        s, zero = _char(d2, radii, swin, order)
        fshape = tuple(m - 1 if a == axis else m for a, m in enumerate(shape))
        fn = jnp.asarray(fshape)
        live = on_mesh[:, None] & jnp.all((cand >= 0) & (cand < fn), axis=-1)
        out[key] = _product_map(fshape, cand, s, zero, live, dt)
    return out


def spline_maps(coords, radii, grid: GridSpec, eps_in: float, eps_out: float, swin: float,
                irad: float, kappa2_phys: float, order: int, offsets) -> dict:
    """`srfm spl2/spl4` 的 JAX 布局面介电与 κ̄² (eps_x/eps_y/eps_z/kbar2/access)。"""
    a = spline_accessibility(coords, radii, grid, swin, irad, order, offsets)
    de = eps_out - eps_in
    return {"eps_x": de * a["s_x"] + eps_in, "eps_y": de * a["s_y"] + eps_in,
            "eps_z": de * a["s_z"] + eps_in,
            "kbar2": (eps_out * kappa2_phys) * a["access"], "access": a["access"]}
