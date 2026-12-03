"""Coordinate gradients of the two-state PB energy on smooth surface models.

The default MM/PBSA path is unchanged.  This module is a separate entry point
for ``surface="gaussian"`` with spline charge assignment (spl2/spl4).  Binary
and fraction surfaces, and the current GCS-backed ``gaussian_gap`` surface,
are rejected because their coordinate dependence is piecewise constant.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from ..constants import KT_TO_KCAL
from .assemble import make_statics, solvent_config
from .charges import assign_density_bspline_vectorized, source_term
from .grid import GridSpec
from .observables import state_energy_bspline_kT, state_energy_volume_kT
from .operator import coulomb_boundary_values, dh_boundary_values
from .boundary import mdh_boundary_values, sdh_boundary_values
from .single_state import PBProblem, SolveConfig, solve_state_diff
from .surface import build_maps


def _shell_field(st, values):
    return jnp.zeros(st.grid.shape, st.dt).reshape(-1).at[st.shell_flat].set(values).reshape(st.grid.shape)


def _solvent_boundary(coords, q, radii, st, params, boundary):
    if boundary == "zero":
        return jnp.zeros(st.grid.shape, st.dt)
    if boundary == "dh_netcharge":
        dist = jnp.linalg.norm(coords - st.center, axis=1)
        a = jnp.max(jnp.where(q != 0, dist, -jnp.inf)) + params.ion_radius
        return _shell_field(st, dh_boundary_values(st.shell_xyz, st.center, q.sum(),
                                                    params.eps_out, st.kappa, a))
    if boundary == "mdh":
        return _shell_field(st, mdh_boundary_values(st.shell_xyz, coords, q, radii,
                                                    params.eps_out, st.kappa))
    if boundary == "sdh":
        return _shell_field(st, sdh_boundary_values(st.shell_xyz, coords, q, radii,
                                                    params.eps_in, params.eps_out, st.kappa))
    raise ValueError(f'boundary 必须是 "zero"/"dh_netcharge"/"mdh"/"sdh"，得到 {boundary!r}')


def _reference_problem(coords, q, b, st, params, reference_boundary):
    shape, dt = st.grid.shape, st.dt
    zero = jnp.zeros(shape, dt)
    if reference_boundary == "zero":
        u_bc = zero
    elif reference_boundary == "coulomb":
        ubr = coulomb_boundary_values(st.shell_xyz, coords, q, params.eps_in,
                                      atom_block=params.boundary_atom_block)
        u_bc = _shell_field(st, ubr)
    else:
        raise ValueError(f'reference_boundary 必须是 "zero"/"coulomb"，得到 {reference_boundary!r}')
    ex = jnp.full((shape[0] - 1, shape[1], shape[2]), params.eps_in, dt)
    ey = jnp.full((shape[0], shape[1] - 1, shape[2]), params.eps_in, dt)
    ez = jnp.full((shape[0], shape[1], shape[2] - 1), params.eps_in, dt)
    return PBProblem(b, ex, ey, ez, zero, u_bc)


def make_force_solver(grid: GridSpec, radii, params, *, chgm: str = "spl2",
                      boundary: str = "dh_netcharge", reference_boundary: str = "coulomb"):
    """Return ``force_fn(coords, q, radii_arr)`` for a smooth two-state PB energy.

    The returned dictionary contains ``force_kcal_mol_A`` (negative coordinate
    gradient), ``energy_kcal_mol`` and convergence diagnostics.  The reference
    state always uses differentiable PCG, regardless of ``params.ref_solver``.
    """
    if params.surface != "gaussian":
        raise ValueError('Phase 4.2 坐标力只支持 surface="gaussian"；'
                         'binary/fraction/gaussian_gap 当前含二值栅格化，不能提供光滑坐标力')
    if params.gauss_selfcorr:
        # 自项修正表按三线性 (spl0) 电荷标定 (gauss_selfcorr.py 文首)，且对坐标只连续：
        # 格子中点 f=0.5 的折叠处力断开 (2026-12-03 验收实测：单离子 h=0.5 跨 x=0.25 力
        # +103.2 -> -104.9 kcal/mol/Å)。不能加到 spl2/spl4 的光滑力能量上。
        raise ValueError("Phase 4.2 坐标力不支持 gauss_selfcorr=True：修正表按 spl0 标定，"
                         "且对坐标不光滑；请设 gauss_selfcorr=False")
    if params.nonlinear:
        raise ValueError("Phase 4.2 坐标力只支持线性 PB")
    if chgm not in ("spl2", "spl4"):
        raise ValueError(f'chgm 必须是 "spl2" 或 "spl4"，得到 {chgm!r}')
    if boundary not in ("zero", "dh_netcharge", "mdh", "sdh"):
        raise ValueError(f"不支持的 boundary: {boundary!r}")
    if reference_boundary not in ("zero", "coulomb"):
        raise ValueError(f"不支持的 reference_boundary: {reference_boundary!r}")

    st = make_statics(grid, radii, params)
    cfg_s = solvent_config(st, params)
    cfg_r = SolveConfig(method="pcg", tol=params.tol, max_iter=params.max_iter, use_mg=False)
    order = int(chgm[-1])

    def energy_and_aux(coords, q, radii_arr):
        rho = assign_density_bspline_vectorized(coords, q, grid, order)
        b = source_term(rho, grid)
        maps = build_maps(
            coords, radii_arr, grid, params.eps_in, params.eps_out,
            params.probe_radius, params.ion_radius, st.kappa2_phys,
            smooth_offsets=st.smooth_offsets, raster_offsets=st.raster_offsets,
            probe_offsets=st.probe_offsets, ion_offsets=st.ion_offsets,
            level_offsets=st.level_offsets, gauss=st.gauss, gap=st.gap,
        )
        u_bc = _solvent_boundary(coords, q, radii_arr, st, params, boundary)
        prob_s = PBProblem(b, maps["eps_x"], maps["eps_y"], maps["eps_z"], maps["kbar2"], u_bc)
        prob_r = _reference_problem(coords, q, b, st, params, reference_boundary)
        sol_s = solve_state_diff(prob_s, grid, cfg_s)
        sol_r = solve_state_diff(prob_r, grid, cfg_r)
        if chgm == "spl2":
            energy = (state_energy_volume_kT(sol_s.u, rho, grid)
                      - state_energy_volume_kT(sol_r.u, rho, grid)) * KT_TO_KCAL
        else:
            energy = (state_energy_bspline_kT(sol_s.u, coords, q, grid, order)
                      - state_energy_bspline_kT(sol_r.u, coords, q, grid, order)) * KT_TO_KCAL
        aux = {
            "iters_solvent": sol_s.iters,
            "iters_ref": sol_r.iters,
            "relres_solvent": sol_s.relres,
            "relres_ref": sol_r.relres,
            "converged": sol_s.converged & sol_r.converged,
        }
        return energy, aux

    @jax.jit
    def force_fn(coords, q, radii_arr):
        (energy, aux), grad = jax.value_and_grad(energy_and_aux, has_aux=True)(coords, q, radii_arr)
        return {"force_kcal_mol_A": -grad, "energy_kcal_mol": energy, **aux}

    return force_fn


def solve_forces(coords, q, radii, grid: GridSpec, params=None, *, chgm: str = "spl2",
                 boundary: str = "dh_netcharge", reference_boundary: str = "coulomb"):
    """One-shot wrapper around :func:`make_force_solver`."""
    from .energy import PBParams
    params = params if params is not None else PBParams()
    return make_force_solver(grid, radii, params, chgm=chgm, boundary=boundary,
                             reference_boundary=reference_boundary)(coords, q, radii)
