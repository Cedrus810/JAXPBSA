"""库仑边界（κ = 0）的闭式导数：壳层边界值 G 与盒外场能 W 的 custom_jvp（2026-12-06，性能尾巴）。

背景：S4 复合物（N = 1835，壳层/盒面各约 1.7e5 点）参考态库仑边界的梯度在 2080 Ti fp32 上约 57 ms，
是 energy+forces 90 ms 的主要剩余部分（experiments/2026-12-05_jaxpbsa3_gpu/README.md）。原写法让通用自动
微分穿过分块求和，盒外场能还在 checkpoint 反向里嵌了一层对点坐标的 jvp。这里换成闭式式子：

    G(p)  = Σ_j q_j / d_j,              d_j = |p − r_j|
    D(p)  = n·∇_p G = −Σ_j q_j s_j / d_j³,  s_j = (p − r_j)·n
    W̃     = Σ_faces Σ_p w_p G(p) D(p)
    ∂G/∂r_k = q_k (p − r_k)/d³,  ∂G/∂q_k = 1/d
    ∂W̃/∂r_k = q_k Σ_p w_p [D (p − r_k)/d³ + G (n/d³ − 3 s (p − r_k)/d⁵)]
    ∂W̃/∂q_k = Σ_p w_p [D/d − G s/d³]

两者都是 custom_jvp（不是 custom_vjp），所以 jvp、grad、jvp(grad)（HVP）都能用；二阶量由自动微分穿过
这些闭式式子得到。前缀常数（l_B/ε_in 等）不在这里，留给调用方，ε 的参数梯度照常经过前缀。
d 的下限 1e-8 同 2.0 ``coulomb_boundary_values``；点与原子重合时（d ≤ 1e-8）导数按 0 处理。
分块与求和顺序同 ``lower._blocked_atom_sum``，G 的取值与之逐位相同。
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.custom_derivatives import SymbolicZero

_DMIN = 1e-8


def _blocks(coords, q, atom_block):
    n = coords.shape[0]
    nb = -(-n // atom_block)
    pad = nb * atom_block - n
    c_pad = jnp.concatenate([coords, jnp.repeat(coords[:1], pad, axis=0)], axis=0).reshape(nb, atom_block, 3)
    q_pad = jnp.concatenate([q, jnp.zeros((pad,), q.dtype)]).reshape(nb, atom_block)
    return c_pad, q_pad, n


def _pair(points, cb):
    diff = points[:, None, :] - cb[None, :, :]
    d = jnp.sqrt((diff ** 2).sum(-1))
    far = d > _DMIN
    inv = 1.0 / jnp.maximum(d, _DMIN)
    inv3 = jnp.where(far, inv * inv * inv, 0.0)
    return diff, inv, inv3, far


# ---------------------------------------------------------------------------------------------------------
# 壳层边界值 G(points)
# ---------------------------------------------------------------------------------------------------------
@jax.custom_jvp
def coulomb_sum(points, coords, q):
    """Σ_j q_j / max(|p − r_j|, 1e-8)，按 128 原子分块（无前缀常数）。"""
    c_pad, q_pad, _ = _blocks(coords, q, 128)

    def step(acc, x):
        cb, qb = x
        d = jnp.sqrt(((points[:, None, :] - cb[None, :, :]) ** 2).sum(-1))
        return acc + (qb[None, :] / jnp.maximum(d, _DMIN)).sum(-1), None

    acc, _ = jax.lax.scan(step, jnp.zeros(points.shape[0], points.dtype), (c_pad, q_pad))
    return acc


def _coulomb_sum_jvp(primals, tangents):
    points, coords, q = primals
    pdot, cdot, qdot = tangents
    out = coulomb_sum(points, coords, q)
    zp, zc, zq = (isinstance(t, SymbolicZero) for t in (pdot, cdot, qdot))
    if zc and zq and zp:
        return out, jnp.zeros_like(out)
    cdot = jnp.zeros_like(coords) if zc else cdot
    qdot = jnp.zeros_like(q) if zq else qdot
    c_pad, q_pad, n = _blocks(coords, q, 128)
    cd_pad, qd_pad, _ = _blocks(cdot, qdot, 128)
    pd = None if zp else pdot

    pt = points.T  # [3,S]
    pdt = None if pd is None else pd.T

    @jax.checkpoint
    def blk(cb, qb, cdb, qdb):
        # [B,S] 布局：前向切线沿 B 求和；反向（JAX 自动转置）对 ṙ、q̇ 是沿 S（最后一维）的行归约
        dx = [pt[i][None, :] - cb[:, i][:, None] for i in range(3)]
        d = jnp.sqrt(dx[0] ** 2 + dx[1] ** 2 + dx[2] ** 2)
        inv = 1.0 / jnp.maximum(d, _DMIN)
        inv3 = jnp.where(d > _DMIN, inv * inv * inv, 0.0)
        wm = qb[:, None] * inv3
        proj = dx[0] * cdb[:, 0:1] + dx[1] * cdb[:, 1:2] + dx[2] * cdb[:, 2:3]
        if pdt is not None:
            proj = proj - (dx[0] * pdt[0][None, :] + dx[1] * pdt[1][None, :] + dx[2] * pdt[2][None, :])
        return (qdb[:, None] * inv + wm * proj).sum(0)

    def step(acc, x):
        return acc + blk(*x), None

    tan, _ = jax.lax.scan(step, jnp.zeros(points.shape[0], points.dtype), (c_pad, q_pad, cd_pad, qd_pad))
    return out, tan


coulomb_sum.defjvp(_coulomb_sum_jvp, symbolic_zeros=True)


# ---------------------------------------------------------------------------------------------------------
# 盒外场能 W̃ = Σ_faces Σ_p w_p G D
# ---------------------------------------------------------------------------------------------------------
def _face_gd(pts, nrm, c_pad, q_pad):
    ax_n = nrm  # [3]

    def step(acc, x):
        cb, qb = x
        diff, inv, inv3, _ = _pair(pts, cb)
        s = (diff * ax_n).sum(-1)
        g, dd = acc
        return (g + (qb[None, :] * inv).sum(-1), dd - (qb[None, :] * s * inv3).sum(-1)), None

    z = jnp.zeros(pts.shape[0], pts.dtype)
    (g, dd), _ = jax.lax.scan(step, (z, z), (c_pad, q_pad))
    return g, dd


def _faces_cast(faces, dt):
    return [tuple(x.astype(dt) for x in f) for f in faces]


def make_exterior(faces):
    """faces：``lower._box_faces`` 的 (点 [S,3], 权重 [S], 外法向 [3]) 元组。返回 custom_jvp 的 W̃(coords, q)。"""

    @jax.custom_jvp
    def w_tilde(coords, q):
        c_pad, q_pad, _ = _blocks(coords, q, 128)
        tot = jnp.zeros((), coords.dtype)
        for pts, w, nrm in _faces_cast(faces, coords.dtype):
            g, dd = _face_gd(pts, nrm, c_pad, q_pad)
            tot = tot + jnp.sum(w * g * dd)
        return tot

    def value_and_grad_w(coords, q):
        c_pad, q_pad, n = _blocks(coords, q, 128)
        tot = jnp.zeros((), coords.dtype)
        gr = jnp.zeros(c_pad.shape, coords.dtype)
        gq = jnp.zeros(q_pad.shape, coords.dtype)
        for pts, w, nrm in _faces_cast(faces, coords.dtype):
            g, dd = _face_gd(pts, nrm, c_pad, q_pad)
            tot = tot + jnp.sum(w * g * dd)
            a, b = w * dd, w * g  # 每点系数

            pt = pts.T  # [3,S]

            def blk(x, pt=pt, nrm=nrm, a=a, b=b):
                # [B,S] 布局，沿 S（最后一维）求和：XLA 融合成一个多输出行归约核，不生成 [S,B,3] 中间量
                cb, qb = x
                dx = [pt[i][None, :] - cb[:, i][:, None] for i in range(3)]
                d = jnp.sqrt(dx[0] ** 2 + dx[1] ** 2 + dx[2] ** 2)
                far = d > _DMIN
                inv = 1.0 / jnp.maximum(d, _DMIN)
                inv3 = jnp.where(far, inv * inv * inv, 0.0)
                s = dx[0] * nrm[0] + dx[1] * nrm[1] + dx[2] * nrm[2]
                inv5s = jnp.where(far, inv3 * inv * inv * s, 0.0)
                alpha = a[None, :] * inv3 - 3.0 * b[None, :] * inv5s  # vec = α (p − r) + β n
                beta = b[None, :] * inv3
                gr_b = jnp.stack([(alpha * dx[i] + beta * nrm[i]).sum(-1) for i in range(3)], axis=-1)
                gq_b = (a[None, :] * inv - b[None, :] * s * inv3).sum(-1)
                return qb[:, None] * gr_b, gq_b

            gr_f, gq_f = jax.lax.map(jax.checkpoint(blk), (c_pad, q_pad))
            gr, gq = gr + gr_f, gq + gq_f
        return tot, gr.reshape(-1, 3)[:n], gq.reshape(-1)[:n]

    @w_tilde.defjvp
    def _jvp(primals, tangents):
        coords, q = primals
        cdot, qdot = tangents
        val, gr, gq = value_and_grad_w(coords, q)
        return val, jnp.sum(gr * cdot) + jnp.sum(gq * qdot)

    w_tilde.value_and_grad = value_and_grad_w
    return w_tilde
