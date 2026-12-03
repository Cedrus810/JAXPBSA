"""原子 -> 单态 PB 问题 (2.0 设计稿 §现有底座与第一处重构)。

这里的每一行都来自原 make_frame_solver; 拆开是为了让源项、面介电、κ̄² 和壳层能逐项检查、
替换或从外部注入。数值不变由 tests/test_pb_golden.py 锁定。
"""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from .. import dtype as _dtype
from ..constants import debye_kappa2
from .charges import assign_density, source_term
from .gauss_selfcorr import load_table
from .grid import GridSpec
from .operator import (coulomb_boundary_values, dh_boundary_values, interior_mask,
                       shell_indices)
from .single_state import PBProblem, SolveConfig
from .surface import ball_offsets, build_maps

#: "auto" 模式下启用 MG 的节点数下限。实测交叉点在 0.9–2.1 M 之间(两张卡一致),
#: 取 1.5 M 居中。低于它 MG 的粗层启动延迟压不住, 反而比 Jacobi 慢。
MG_NODE_THRESHOLD = 1_500_000


@dataclass(frozen=True, eq=False)
class Statics:
    grid: GridSpec
    dt: object
    mask: jnp.ndarray
    shell_xyz: jnp.ndarray
    shell_flat: jnp.ndarray
    center: jnp.ndarray
    raster_offsets: jnp.ndarray
    probe_offsets: jnp.ndarray
    ion_offsets: jnp.ndarray
    smooth_offsets: jnp.ndarray
    level_offsets: tuple | None
    gauss: tuple | None
    gap: dict | None
    selfcorr_table: dict | None
    kappa2_phys: float
    kappa: float
    use_mg: bool


def make_statics(grid: GridSpec, radii, params) -> Statics:
    r_max = float(np.max(np.asarray(radii)))
    shell_xyz, shell_flat = shell_indices(grid)
    center = jnp.asarray(np.asarray(grid.origin) + 0.5 * (np.asarray(grid.shape) - 1) * grid.h)
    mask = interior_mask(grid)
    raster_offsets = ball_offsets(r_max + grid.h, grid.h)
    probe_offsets = ball_offsets(params.probe_radius, grid.h)
    ion_offsets = ball_offsets(params.ion_radius, grid.h)
    smooth_offsets = (ball_offsets(params.swin, grid.h) if params.swin > 0
                      else ball_offsets(0.0, grid.h))
    level_offsets = None
    if params.surface == "fraction":
        reach = params.probe_radius + 2 * grid.h
        level_offsets = (ball_offsets(r_max + params.probe_radius + reach, grid.h),
                         ball_offsets(reach, grid.h), reach)
    gauss = gap = selfcorr_table = None
    if params.surface == "gaussian_gap":
        from .surface import gap_config
        gap = gap_config(grid.h, r_max, params.gap_sigma, params.gauss_m, params.eps_gap,
                         params.eps_vacuum, params.gcs_probe, params.gcs_sigma2, params.gcs_tau,
                         params.gcs_normalize)
    elif params.surface == "gaussian":
        gauss = (ball_offsets(3.0 * params.gauss_sigma * r_max + grid.h, grid.h), params.gauss_sigma)
        if params.gauss_selfcorr:
            selfcorr_table = load_table(params.eps_in, params.eps_out)
    elif params.surface not in ("binary", "fraction"):
        raise ValueError('surface 必须是 "binary"/"fraction"/"gaussian"/"gaussian_gap", '
                         f'得到 {params.surface!r}')
    if params.nonlinear and params.temperature_K != 298.15:
        # u 的单位是 298.15 K 的 kT/e(源项 BJERRUM_VAC、能量 KT_TO_KCAL 都固定在 298.15 K);
        # 线性方程对此无感, sinh(u) 不行 —— 其他温度会静默给错数
        raise ValueError("nonlinear=True 只支持 temperature_K=298.15, "
                         f"得到 {params.temperature_K}")
    kappa2_phys = debye_kappa2(params.ionic_strength_M, params.eps_out, params.temperature_K)
    kappa = float(np.sqrt(kappa2_phys)) if kappa2_phys > 0 else 0.0
    if params.precond not in ("auto", "mg", "jacobi"):
        raise ValueError(f'precond 必须是 "auto"/"mg"/"jacobi", 得到 {params.precond!r}')
    use_mg = params.precond == "mg" or (
        params.precond == "auto" and int(np.prod(grid.shape)) >= MG_NODE_THRESHOLD)
    dt = _dtype()
    return Statics(grid=grid, dt=dt, mask=mask, shell_xyz=shell_xyz.astype(dt),
                   shell_flat=shell_flat, center=center.astype(dt),
                   raster_offsets=raster_offsets, probe_offsets=probe_offsets,
                   ion_offsets=ion_offsets, smooth_offsets=smooth_offsets,
                   level_offsets=level_offsets, gauss=gauss, gap=gap,
                   selfcorr_table=selfcorr_table, kappa2_phys=kappa2_phys, kappa=kappa,
                   use_mg=use_mg)


def solvent_config(st: Statics, params) -> SolveConfig:
    return SolveConfig(method="pcg", tol=params.tol, max_iter=params.max_iter,
                       use_mg=st.use_mg, mg_min_n=params.mg_min_n, mg_nu=params.mg_nu,
                       mg_coarse_sweeps=params.mg_coarse_sweeps, mg_coarse=params.mg_coarse,
                       mg_dense_max_n=params.mg_dense_max_n, nonlinear=params.nonlinear,
                       newton_max_iter=params.newton_max_iter,
                       newton_inner_tol=params.newton_inner_tol)


def reference_config(st: Statics, params) -> SolveConfig:
    if st.gap is not None:  # 真空态变系数: MG-PCG (原第 368–375 行)
        return SolveConfig(method="pcg", tol=params.tol, max_iter=params.max_iter,
                           use_mg=st.use_mg, mg_min_n=params.mg_min_n, mg_nu=params.mg_nu,
                           mg_coarse_sweeps=params.mg_coarse_sweeps, mg_coarse=params.mg_coarse,
                           mg_dense_max_n=params.mg_dense_max_n)
    if params.ref_solver == "dst":
        return SolveConfig(method="dst", dst_eps=params.eps_in)
    # 原第 386–390 行: 参考态 PCG 只用 Jacobi, 不用 MG
    return SolveConfig(method="pcg", tol=params.tol, max_iter=params.max_iter, use_mg=False)


def _shell_field(st: Statics, values: jnp.ndarray) -> jnp.ndarray:
    shape = st.grid.shape
    return jnp.zeros(shape, st.dt).reshape(-1).at[st.shell_flat].set(values).reshape(shape)


def assemble_solvent(coords, q, radii, st: Statics, params, boundary: str = "dh_netcharge"):
    grid = st.grid
    b = source_term(assign_density(coords, q, grid), grid)
    maps = build_maps(
        coords, radii, grid, params.eps_in, params.eps_out,
        params.probe_radius, params.ion_radius, st.kappa2_phys,
        smooth_offsets=st.smooth_offsets, raster_offsets=st.raster_offsets,
        probe_offsets=st.probe_offsets, ion_offsets=st.ion_offsets,
        level_offsets=st.level_offsets, gauss=st.gauss, gap=st.gap,
    )
    if boundary == "dh_netcharge":
        # a 只在有效原子上取: 被屏蔽的原子 (q==0) 被挪到盒外 (见 energy._species)
        dist = jnp.linalg.norm(coords - st.center, axis=1)
        a = jnp.max(jnp.where(q != 0, dist, -jnp.inf)) + params.ion_radius
        ub = dh_boundary_values(st.shell_xyz, st.center, q.sum(), params.eps_out, st.kappa, a)
        u_bc = _shell_field(st, ub)
    elif boundary == "zero":  # 新入口专用; dtype 跟源项走, 不受全局精度影响
        u_bc = jnp.zeros(grid.shape, b.dtype)
    else:
        raise ValueError(f'boundary 必须是 "dh_netcharge" 或 "zero", 得到 {boundary!r}')
    prob = PBProblem(b, maps["eps_x"], maps["eps_y"], maps["eps_z"], maps["kbar2"], u_bc)
    return prob, maps


def assemble_reference(coords, q, b, maps, st: Statics, params) -> PBProblem:
    shape, dt = st.grid.shape, st.dt
    zero = jnp.zeros(shape, dt)
    if st.gap is not None:
        ubr = coulomb_boundary_values(st.shell_xyz, coords, q, params.eps_vacuum,
                                      atom_block=params.boundary_atom_block)
        return PBProblem(b, maps["eps_v_x"], maps["eps_v_y"], maps["eps_v_z"], zero,
                         _shell_field(st, ubr))
    ubr = coulomb_boundary_values(st.shell_xyz, coords, q, params.eps_in,
                                  atom_block=params.boundary_atom_block)
    ex = jnp.full((shape[0] - 1, shape[1], shape[2]), params.eps_in, dt)
    ey = jnp.full((shape[0], shape[1] - 1, shape[2]), params.eps_in, dt)
    ez = jnp.full((shape[0], shape[1], shape[2] - 1), params.eps_in, dt)
    return PBProblem(b, ex, ey, ez, zero, _shell_field(st, ubr))
