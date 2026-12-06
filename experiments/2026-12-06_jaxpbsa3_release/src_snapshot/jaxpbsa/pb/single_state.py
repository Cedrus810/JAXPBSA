"""单态 PB 求解 (2.0 设计稿 §数据流和接口: 单态求解)。

输入是已离散的单态问题 (源项、三个面介电、κ̄²、Dirichlet 壳层), 输出这一态的电势与收敛诊断。
不做能量、不做参考态 —— 那些由调用方用 observables.py 组合。

壳层与初值分开传: u_bc 只提供壳层, u_init 只提供内部 (暖启动只复用内部电势, 设计稿同节)。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .dst import solve_reference
from .grid import GridSpec
from .multigrid import build_levels, make_preconditioner
from .nonlinear import npb_newton
from .operator import apply_operator, interior_mask, jacobi_diagonal
from .solver import pcg_solve


class PBProblem(NamedTuple):
    b: jnp.ndarray      # [nx,ny,nz] 源项 4π·l_B,vac·ρ (ρ: e/Å³)
    eps_x: jnp.ndarray  # [nx-1,ny,nz] 节点 i 与 i+1 之间的面介电
    eps_y: jnp.ndarray  # [nx,ny-1,nz]
    eps_z: jnp.ndarray  # [nx,ny,nz-1]
    kbar2: jnp.ndarray  # [nx,ny,nz] κ̄² = ε·κ² (Å⁻²)
    u_bc: jnp.ndarray   # [nx,ny,nz] 壳层 = Dirichlet 值 (kT/e); 内点不使用


class PBSolution(NamedTuple):
    u: jnp.ndarray          # [nx,ny,nz] kT/e
    iters: jnp.ndarray      # int32; 非线性时千位 = Newton 步数 (沿用 energy.py 约定)
    relres: jnp.ndarray     # 真残差 / ‖b·mask‖
    converged: jnp.ndarray  # bool


@dataclass(frozen=True)
class SolveConfig:
    method: str = "pcg"            # "pcg" | "dst" (仅均匀介电、κ̄²≡0、线性)
    tol: float = 1e-5
    max_iter: int = 2000
    use_mg: bool = False
    mg_min_n: int = 7
    mg_nu: int = 2
    mg_coarse_sweeps: int = 50
    # 粗层尾部: "dense" 预算稠密矩阵 (2026-12-03 起默认, 设计稿 3_9_TO_4 §2.7) | "sweeps"
    # 逐次光滑 (此前行为, 复现旧结果用)。两者只差舍入, 不逐位相同。只作用于线性 PCG 这一步,
    # 非线性 Newton 内仍用 "sweeps"。
    mg_coarse: str = "dense"
    mg_dense_max_n: int = 1024
    dst_eps: float | None = None   # method="dst" 时的均匀介电常数
    nonlinear: bool = False
    newton_max_iter: int = 60
    newton_inner_tol: float = 1e-3


def check_shapes(problem: PBProblem, grid: GridSpec) -> None:
    nx, ny, nz = grid.shape
    want = {"b": (nx, ny, nz), "eps_x": (nx - 1, ny, nz), "eps_y": (nx, ny - 1, nz),
            "eps_z": (nx, ny, nz - 1), "kbar2": (nx, ny, nz), "u_bc": (nx, ny, nz)}
    for k, s in want.items():
        got = tuple(getattr(problem, k).shape[-3:])
        if got != s:
            raise ValueError(f"PBProblem.{k} 形状 {got}, 网格 {grid.shape} 要求 {s}")


def solve_state(problem: PBProblem, grid: GridSpec, cfg: SolveConfig,
                u_init: jnp.ndarray | None = None) -> PBSolution:
    check_shapes(problem, grid)
    mask = interior_mask(grid)
    dt = problem.b.dtype
    h = grid.h
    ex, ey, ez, k2 = problem.eps_x, problem.eps_y, problem.eps_z, problem.kbar2

    def apply_a(u):
        return apply_operator(u, ex, ey, ez, k2, h)

    if cfg.method == "dst":
        if cfg.nonlinear or cfg.dst_eps is None:
            raise ValueError("method='dst' 只解均匀介电、κ̄²≡0 的线性问题, 且必须给 dst_eps")
        u0 = jnp.where(mask, jnp.zeros_like(problem.u_bc), problem.u_bc)
        u = solve_reference(problem.b, u0, apply_a, cfg.dst_eps, h)
        return PBSolution(u, jnp.asarray(0, jnp.int32), jnp.zeros((), dt), jnp.asarray(True))
    if cfg.method != "pcg":
        raise ValueError(f'method 必须是 "pcg" 或 "dst", 得到 {cfg.method!r}')

    u_start = jnp.zeros(grid.shape, dt) if u_init is None else u_init * mask
    u0 = jnp.where(mask, u_start, problem.u_bc)
    pre = None
    if cfg.use_mg:
        pre = make_preconditioner(build_levels(ex, ey, ez, k2, h, min_n=cfg.mg_min_n),
                                  nu1=cfg.mg_nu, nu2=cfg.mg_nu,
                                  coarse_sweeps=cfg.mg_coarse_sweeps, coarse=cfg.mg_coarse,
                                  dense_max_n=cfg.mg_dense_max_n)
    u, it, rr, ok = pcg_solve(apply_a, problem.b, u0, jacobi_diagonal(ex, ey, ez, k2, h), mask,
                              precond=pre, tol=cfg.tol, max_iter=cfg.max_iter)
    if cfg.nonlinear:
        # LPB 解作初值 -> 阻尼 Newton (同原 make_frame_solver)
        u, n_newt, rr, ok_n = npb_newton(
            ex, ey, ez, k2, problem.b, u, mask, h, tol=cfg.tol,
            inner_tol=cfg.newton_inner_tol, max_newton=cfg.newton_max_iter,
            max_iter=cfg.max_iter, use_mg=cfg.use_mg, mg_min_n=cfg.mg_min_n,
            mg_nu=cfg.mg_nu, mg_coarse_sweeps=cfg.mg_coarse_sweeps)
        ok = ok & ok_n
        it = it + 1000 * n_newt
    return PBSolution(u, it, rr, ok)


def solve_state_diff(problem: PBProblem, grid: GridSpec, cfg: SolveConfig,
                     u_init: jnp.ndarray | None = None) -> PBSolution:
    """线性 PCG 的隐式可微入口；不改 ``solve_state`` 的默认路径。

    将壳层势 ``g`` 与内点修正 ``v`` 分开，在完整网格上解对称系统
    ``M A M v + (I-M)v = M(b-Ag)``。``custom_linear_solve`` 只对 matvec 与
    右端求导，PCG/MG 预条件器内部视为黑盒。仅支持线性 ``method="pcg"``。
    """
    check_shapes(problem, grid)
    if cfg.nonlinear:
        raise ValueError("solve_state_diff 只支持线性 PCG，不支持 nonlinear")
    if cfg.method != "pcg":
        raise ValueError("solve_state_diff 只支持 method='pcg'")

    mask = interior_mask(grid)
    h = grid.h
    ex, ey, ez, k2 = problem.eps_x, problem.eps_y, problem.eps_z, problem.kbar2

    def apply_a(u):
        return apply_operator(u, ex, ey, ez, k2, h)

    g = jnp.where(mask, jnp.zeros_like(problem.u_bc), problem.u_bc)

    def matvec(v):
        return apply_a(v * mask) * mask + (~mask) * v

    rhs = (problem.b - apply_a(g)) * mask
    diag = jacobi_diagonal(ex, ey, ez, k2, h)
    pre = None
    if cfg.use_mg:
        pre = make_preconditioner(build_levels(ex, ey, ez, k2, h, min_n=cfg.mg_min_n),
                                  nu1=cfg.mg_nu, nu2=cfg.mg_nu,
                                  coarse_sweeps=cfg.mg_coarse_sweeps, coarse=cfg.mg_coarse,
                                  dense_max_n=cfg.mg_dense_max_n)

    b_norm = jnp.sqrt(jnp.sum((problem.b * mask) ** 2))
    rhs_norm = jnp.sqrt(jnp.sum(rhs * rhs))
    # pcg_solve 的相对容差按自己的 RHS 范数缩放；换算回原方程的 ||b|| 判据，
    # 使前向迭代数与 solve_state 相同。伴随 RHS 没有这个缩放，使用常规 tol。
    tol_forward = cfg.tol * b_norm / jnp.where(rhs_norm > 0, rhs_norm, 1.0)
    v0 = jnp.zeros_like(rhs) if u_init is None else u_init * mask

    def solve(matvec_fn, b):
        v, it, rr, ok = pcg_solve(matvec_fn, b, v0, diag, mask, precond=pre,
                                  tol=tol_forward, max_iter=cfg.max_iter)
        return v, (it, rr, ok)

    def transpose_solve(matvec_fn, b):
        v, it, rr, ok = pcg_solve(matvec_fn, b, jnp.zeros_like(b), diag, mask, precond=pre,
                                  tol=cfg.tol, max_iter=cfg.max_iter)
        return v, (it, rr, ok)

    v, (it, _, _) = jax.lax.custom_linear_solve(
        matvec, rhs, solve, transpose_solve=transpose_solve, symmetric=True, has_aux=True)
    u = g + v

    # 诊断口径与 solve_state 相同：真残差相对原源项范数，而不是修正方程 RHS。
    r = (problem.b - apply_a(u)) * mask
    nr = jnp.sqrt(jnp.sum(r * r))
    relres = nr / jnp.where(b_norm > 0, b_norm, jnp.ones_like(b_norm))
    converged = jnp.isfinite(nr) & (nr <= cfg.tol * b_norm + 1e-12)
    return PBSolution(u, it, relres, converged)
