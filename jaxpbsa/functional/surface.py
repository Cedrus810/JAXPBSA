"""3.0 的样条介电表面：与 APBS ``srfm spl2/spl4`` 同一数学模型，spl4 用稳定形式求值。

APBS（及 2.0 ``pb/surface_spline.py``，为逐位对拍照搬）把 spl4 的七次多项式按 d 的单项式幂和求值，
有消去误差。2026-12-05 实测（experiments/2026-12-05_jaxpbsa3_m06/probe_spl4_smoothstep.log）：
APBS 多项式与七次 smoothstep s = t⁴(35 − 84t + 70t² − 20t³)，t = (d − (R−w))/(2w)，在
R=1.2/2.0/4.0（w=0.3）与 R=2.0（w=0.1）上最大差 9.1e-11 / 2.0e-9 / 2.2e-7 / 2.9e-6——
即同一个多项式（两端 0–3 阶导连续的唯一七次多项式），差值只是单项式求值噪声。该噪声使
jit 内外构图差到 1.2e-7、能量差到 1e-9（相对），并限制有限差分与二阶导（细化稿 §6.3）。

本模块按 t 求值，其余（log 空间连乘、内核计数、盒外/零半径原子、离子可及度用 R + irad、
面在半格处）与 2.0 ``spline_accessibility`` 相同；spl2 直接沿用 2.0 的单原子函数（无此噪声）。
2.0 的模块不改，APBS 逐位对拍继续走 2.0 路径。
"""
from __future__ import annotations

import jax.numpy as jnp

from ..pb.grid import GridSpec
from ..pb.surface_spline import VPMGSMALL, _char as _char_apbs, _product_map


def _char_stable(d2, rad, w, order):
    if order == 2:
        return _char_apbs(d2, rad, w, order)
    rad = rad[:, None]
    outer = rad + w
    inner = jnp.maximum(0.0, rad - w)
    band = (d2 > inner * inner) & (d2 < outer * outer)
    core = d2 <= inner * inner
    d = jnp.sqrt(jnp.where(band, d2, 1.0))
    t = jnp.clip((d - (rad - w)) / (2.0 * w), 0.0, 1.0)
    v = t ** 4 * (35.0 + t * (-84.0 + t * (70.0 - 20.0 * t)))
    v = jnp.clip(v, 0.0, 1.0)
    # 连乘在 log 空间做（_product_map）：二阶导里有 ṡ²/s²，v 小到 ṡ² 与 s² 都下溢时得 0/0 = NaN。
    # 2026-12-06 实测：a6 复合物 h 0.8 Å fp32 的 HVP 有 7 个原子行为 NaN，fp64 无（experiments/2026-12-06_paper_a6/diag_nan/）。
    # v < √tiny（fp32 1.1e-19，fp64 1.5e-154）按 0 计：ε 的变化 ≤ (ε_out − ε_in)·√tiny，低于该精度的舍入。
    vmin = jnp.sqrt(jnp.finfo(v.dtype).tiny)
    s = jnp.where(band, v, jnp.where(core, 0.0, 1.0))
    return s, core | (band & (v < vmin))


def spline_accessibility_stable(coords, radii, grid: GridSpec, swin: float, irad: float,
                                order: int, offsets) -> dict:
    """同 2.0 ``spline_accessibility``，单原子函数换成 ``_char_stable``。"""
    if order not in (2, 4):
        raise ValueError(f"order 必须是 2 或 4，得到 {order!r}")
    dt = coords.dtype
    h = grid.h
    origin = jnp.asarray(grid.origin, dt)
    shape = tuple(grid.shape)
    n = jnp.asarray(shape)
    upper = origin + (n - 1).astype(dt) * h
    on_mesh = jnp.all((coords > origin) & (coords < upper), axis=1) & (radii > VPMGSMALL)
    cell = jnp.rint((coords - origin) / h).astype(jnp.int32)
    cand = cell[:, None, :] + offsets[None, :, :]
    nodes = origin + cand.astype(dt) * h
    out = {}
    d2 = ((coords[:, None, :] - nodes) ** 2).sum(-1)
    s, zero = _char_stable(d2, radii + irad, swin, order)
    live = on_mesh[:, None] & jnp.all((cand >= 0) & (cand < n), axis=-1)
    out["access"] = _product_map(shape, cand, s, zero, live, dt)
    for axis, key in enumerate(("s_x", "s_y", "s_z")):
        shift = jnp.zeros(3, dt).at[axis].set(0.5 * h)
        d2 = ((coords[:, None, :] - (nodes + shift)) ** 2).sum(-1)
        s, zero = _char_stable(d2, radii, swin, order)
        fshape = tuple(m - 1 if a == axis else m for a, m in enumerate(shape))
        fn = jnp.asarray(fshape)
        live = on_mesh[:, None] & jnp.all((cand >= 0) & (cand < fn), axis=-1)
        out[key] = _product_map(fshape, cand, s, zero, live, dt)
    return out


def spline_maps_stable(coords, radii, grid: GridSpec, eps_in: float, eps_out: float, swin: float,
                       irad: float, kappa2_phys: float, order: int, offsets) -> dict:
    a = spline_accessibility_stable(coords, radii, grid, swin, irad, order, offsets)
    de = eps_out - eps_in
    return {"eps_x": de * a["s_x"] + eps_in, "eps_y": de * a["s_y"] + eps_in,
            "eps_z": de * a["s_z"] + eps_in,
            "kbar2": (eps_out * kappa2_phys) * a["access"], "access": a["access"]}
