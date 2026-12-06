"""Geometric multigrid V-cycle for the variable-coefficient PB operator (§3.7).

Jacobi-PCG needs ~(L/h)^0.64 iterations (measured: 142/174/221 at h=1.0/0.75/0.5
on S4). Multigrid removes that dependence: each V-cycle costs ~2-3 fine-grid
operator applies, and the iteration count should be roughly h-independent.

Vertex-centred coarsening, n_c = (n_f-1)/2 + 1, which is exactly what the APBS
dime family (2^a·c+1) gives: 193 -> 97 -> 49 -> 25 -> 13 -> 7. Level shapes are
computed on the host, so every array shape is static and the whole V-cycle is
one jit/vmap-able function.

Everything below the top level solves the *correction* equation with homogeneous
Dirichlet data, so boundary nodes stay zero at every level; the caller's
Dirichlet values live only in `u0`.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .operator import apply_operator, jacobi_diagonal

OMEGA = 0.8  # damped-Jacobi weight; 3-D Laplacian optimum is ~6/7


def _to_last(x, axis):
    return jnp.moveaxis(x, axis, -1)


def _prolong_axis(c: jnp.ndarray, axis: int) -> jnp.ndarray:
    """Linear interpolation along one axis: length m -> 2m−1."""
    c = _to_last(c, axis)
    mid = 0.5 * (c[..., :-1] + c[..., 1:])
    pairs = jnp.stack([c[..., :-1], mid], axis=-1).reshape(c.shape[:-1] + (2 * c.shape[-1] - 2,))
    out = jnp.concatenate([pairs, c[..., -1:]], axis=-1)
    return jnp.moveaxis(out, -1, axis)


def _restrict_axis(f: jnp.ndarray, axis: int) -> jnp.ndarray:
    """Full weighting [1,2,1]/4 along one axis: length 2m−1 -> m."""
    f = _to_last(f, axis)
    m = (f.shape[-1] - 1) // 2 + 1
    pad = [(0, 0)] * (f.ndim - 1) + [(1, 1)]
    fp = jnp.pad(f, pad)          # zero outside == homogeneous Dirichlet
    out = (0.25 * fp[..., 0::2][..., :m]
           + 0.5 * fp[..., 1::2][..., :m]
           + 0.25 * fp[..., 2::2][..., :m])
    return jnp.moveaxis(out, -1, axis)


def restrict(r: jnp.ndarray) -> jnp.ndarray:
    for ax in (-3, -2, -1):
        r = _restrict_axis(r, ax)
    return r


def prolong(e: jnp.ndarray) -> jnp.ndarray:
    for ax in (-3, -2, -1):
        e = _prolong_axis(e, ax)
    return e


def _coarsen_faces(eps_f: jnp.ndarray, axis: int) -> jnp.ndarray:
    """Coarse face coefficient from the two fine faces it spans.

    Along the flux direction the two fine faces are resistors *in series*, so the
    series (harmonic) combination is the right one -- arithmetic averaging here
    smears sharp ε jumps and is the usual reason re-discretised MG stalls on
    dielectric interfaces. Transverse directions are resistors *in parallel*:
    [1,2,1]/4 full-weighting, not injection. Injection keeps one fine face in
    three and drops the interface information in the other two; 1YCR canonical,
    tol 1e-5, ΔG unchanged: CG iterations C/R/L 11/11/9 → 8/9/8 (binary, h=0.5),
    15/15/16 → 11/11/11 (surface="fraction", h=0.5).
    """
    e = _to_last(eps_f, axis)
    a, b = e[..., 0::2], e[..., 1::2]
    k = min(a.shape[-1], b.shape[-1])
    a, b = a[..., :k], b[..., :k]
    ser = jnp.moveaxis(2.0 * a * b / (a + b), -1, axis)
    for tax in (-3, -2, -1):
        if tax != axis and tax - 3 != axis and tax + 3 != axis:
            x = jnp.moveaxis(ser, tax, -1)
            p = jnp.concatenate([x[..., :1], x, x[..., -1:]], -1)  # 端点复制
            x = 0.25 * p[..., 0:-2:2] + 0.5 * p[..., 1:-1:2] + 0.25 * p[..., 2::2]
            ser = jnp.moveaxis(x, -1, tax)
    return ser


def build_levels(eps_x, eps_y, eps_z, kbar2, h, min_n: int = 7):
    """Host-side level hierarchy; all shapes static. Returns list of dicts."""
    levels = [dict(eps_x=eps_x, eps_y=eps_y, eps_z=eps_z, kbar2=kbar2, h=h,
                   diag=jacobi_diagonal(eps_x, eps_y, eps_z, kbar2, h))]
    # 矩形网格必须检查**所有三个轴**: 只看末轴会在某个轴已经到底时继续粗化,
    # 那个轴的 (n-1)/2+1 就不再是合法的顶点中心粗化。
    shp = kbar2.shape[-3:]
    while min(shp) > min_n and all((n - 1) % 2 == 0 for n in shp):
        f = levels[-1]
        ex = _coarsen_faces(f["eps_x"], -3)
        ey = _coarsen_faces(f["eps_y"], -2)
        ez = _coarsen_faces(f["eps_z"], -1)
        k2 = f["kbar2"][..., ::2, ::2, ::2]
        hc = f["h"] * 2.0
        levels.append(dict(eps_x=ex, eps_y=ey, eps_z=ez, kbar2=k2, h=hc,
                           diag=jacobi_diagonal(ex, ey, ez, k2, hc)))
        shp = k2.shape[-3:]
    for lv in levels:
        m = np.ones((lv["kbar2"].shape[-3:]), dtype=bool)
        m[0, :, :] = m[-1, :, :] = False
        m[:, 0, :] = m[:, -1, :] = False
        m[:, :, 0] = m[:, :, -1] = False
        lv["mask"] = jnp.asarray(m)
        # diag vanishes at the 8 corners (no face flux reaches them); those are
        # boundary nodes, but 0/0 = NaN would poison every reduction (see solver.py)
        lv["inv_diag"] = jnp.where(lv["mask"],
                                   1.0 / jnp.where(lv["diag"] > 0, lv["diag"], 1.0), 0.0)
    return levels


def _apply(lv, u):
    return apply_operator(u, lv["eps_x"], lv["eps_y"], lv["eps_z"], lv["kbar2"], lv["h"])


def _smooth(lv, u, b, sweeps):
    """**Python 循环展开, 不用 `fori_loop`。** `sweeps` 是 host 侧常量, 循环次数
    编译期已知, 所以循环边界是白给的 —— 而 XLA:GPU 的每个循环边界都要把计数器
    拷回主机、由主机决定是否再启动一轮, 流水线每次排空。

    nsys 实测(S4, h=0.5, min_n=7): GPU 只忙 37%; 空闲的 66% 紧跟在最粗层光滑
    kernel 之后, 每 triplet 114 个 ~0.87 ms 的洞。16.7 万次 launch 本身是背靠背的
    (中位空隙 0.5 µs), 所以问题从来不是 launch 开销, 是**控制流回主机**。

    同一个坑 surface.py 的 `dilate` 踩过一次(28.95 -> 4.86 ms, 6.0x)。
    """
    for _ in range(int(sweeps)):
        u = u + OMEGA * (b - _apply(lv, u)) * lv["inv_diag"]
    return u


def _interior(x):
    return x[..., 1:-1, 1:-1, 1:-1]


def build_dense_tail(levels, nu1=2, nu2=2, coarse_sweeps=50, max_n=1024):
    """粗层尾部的稠密矩阵 (设计稿 docs/JAXPBSA_2_0_DESIGN_3_9_TO_4.md §2.7)。

    `v_cycle` 进入第 k>=1 层时初值恒为 0, 之后全是线性运算, 所以第 k 层以下的尾部是
    该层 RHS 内点 -> 修正内点的线性映射 (边界 RHS 不起作用, 输出边界恒为 0)。取最浅的
    内点数 <= max_n 的层 k>=1, 把现有尾部批量作用到 n_k 个单位向量上得到矩阵各列。
    与逐次光滑只差舍入 (求和次序不同), 不逐位相等。没有层满足时返回 None (保持逐次光滑)。

    返回 (k, cols), cols[j] = T(e_j) 的内点, 形状 [n_k, n_k]。只支持无前导批维的层
    (批处理走 vmap)。
    """
    for k in range(1, len(levels)):
        shp = tuple(levels[k]["kbar2"].shape[-3:])
        n = int(np.prod([s - 2 for s in shp]))
        if n <= max_n:
            break
    else:
        return None
    dt = levels[k]["kbar2"].dtype
    eye = jnp.eye(n, dtype=dt).reshape((n,) + tuple(s - 2 for s in shp))
    units = jnp.pad(eye, [(0, 0), (1, 1), (1, 1), (1, 1)])
    cols = jax.vmap(lambda e: v_cycle(levels, jnp.zeros_like(e), e, level=k, nu1=nu1, nu2=nu2,
                                      coarse_sweeps=coarse_sweeps))(units)
    return k, _interior(cols).reshape(n, n)


def _apply_dense_tail(cols, b):
    shp = b.shape[-3:]
    # HIGHEST: Ampere 及以后 fp32 matmul 默认可能走 TF32 (误差约 1e-3)
    e = jnp.matmul(_interior(b).reshape(-1), cols, precision=jax.lax.Precision.HIGHEST)
    return jnp.pad(e.reshape(tuple(s - 2 for s in shp)), 1)


def v_cycle(levels, u, b, level=0, nu1=2, nu2=2, coarse_sweeps=50, dense=None):
    lv = levels[level]
    if dense is not None and level == dense[0]:
        return _apply_dense_tail(dense[1], b)   # 第 k>=1 层初值恒为 0, 见 build_dense_tail
    if level == len(levels) - 1:
        return _smooth(lv, u, b, coarse_sweeps)
    u = _smooth(lv, u, b, nu1)
    r = (b - _apply(lv, u)) * lv["mask"]
    ec = v_cycle(levels, jnp.zeros_like(restrict(r)), restrict(r), level + 1,
                 nu1, nu2, coarse_sweeps, dense)
    u = u + prolong(ec) * lv["mask"]
    return _smooth(lv, u, b, nu2)


def mg_solve(levels, b, u0, tol=1e-5, max_cycles=30, nu1=2, nu2=2):
    """Returns (u, cycles, rel_residual). u0 carries the Dirichlet shell values."""
    lv0 = levels[0]
    mask = lv0["mask"]
    rhs = (b - _apply(lv0, u0)) * mask          # correction equation, homogeneous BC
    b_norm = jnp.sqrt((rhs * rhs).sum())

    def cond(st):
        _, k, rr = st
        return (k < max_cycles) & (rr > tol)

    def body(st):
        e, k, _ = st
        e = v_cycle(levels, e, rhs, nu1=nu1, nu2=nu2) * mask
        r = (rhs - _apply(lv0, e)) * mask
        return e, k + 1, jnp.sqrt((r * r).sum()) / b_norm

    e, cycles, rr = jax.lax.while_loop(
        cond, body, (jnp.zeros_like(u0), jnp.asarray(0, jnp.int32),
                     jnp.asarray(1.0, b_norm.dtype)))
    return u0 + e, cycles, rr


def make_preconditioner(levels, cycles: int = 1, nu1: int = 2, nu2: int = 2,
                        coarse_sweeps: int = 50, coarse: str = "sweeps",
                        dense_max_n: int = 1024):
    """One (or `cycles`) V-cycle(s) as a CG preconditioner: r -> z ≈ A⁻¹r.

    **Why a preconditioner and not a solver.** Re-discretised MG diverges on this
    operator at production settings. Measured convergence factor per V-cycle
    (33³, random RHS, ε jump across a sphere):

        jump    1:2     1:10    1:80
        large   0.21    0.27    **1.8 (diverges)**
        small   0.21    0.21    **stalls at 3e-2, then grows**

    ε_in=1 / ε_out=78.5 is exactly the 1:80 column. The cause is the standard
    one: geometric (operator-independent) interpolation cannot represent a
    solution whose normal derivative jumps by 80x across the dielectric
    interface, so the coarse-grid correction is wrong where it matters most.
    CG cannot diverge -- it minimises -- so wrapping the V-cycle in CG turns a
    broken solver into a good preconditioner and keeps the h-independence that
    multigrid buys.

    The proper fix, if MG-as-solver is ever wanted, is operator-dependent
    interpolation (Alcouffe-Brandt / de Zeeuw "black box" MG) or a Galerkin
    coarse operator; both are much more code than this.

    Symmetry (required by CG) holds: restriction is P^T/2³ (the variational
    choice), the Jacobi smoother is symmetric, and nu1 == nu2.
    """
    if nu1 != nu2:
        raise ValueError("nu1 must equal nu2 or the preconditioner is not symmetric")
    if coarse not in ("sweeps", "dense"):
        raise ValueError(f'coarse 必须是 "sweeps" 或 "dense", 得到 {coarse!r}')
    # 本函数默认仍是 "sweeps" (nonlinear.py、gauss_selfcorr.py 走这里); 线性 PCG 的默认 "dense"
    # 由 SolveConfig / PBParams 传入 (2026-12-03 起)。
    # coarse="dense": 粗层尾部预先算成矩阵 (每次求解一次, 在 PCG 循环外), 见 build_dense_tail
    dense = (build_dense_tail(levels, nu1, nu2, coarse_sweeps, dense_max_n)
             if coarse == "dense" else None)

    def precond(r):
        z = jnp.zeros_like(r)
        for _ in range(cycles):
            z = v_cycle(levels, z, r, nu1=nu1, nu2=nu2,
                        coarse_sweeps=coarse_sweeps, dense=dense) * levels[0]["mask"]
        return z

    return precond
