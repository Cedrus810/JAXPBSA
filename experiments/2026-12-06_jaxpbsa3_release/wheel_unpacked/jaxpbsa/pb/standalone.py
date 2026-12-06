"""独立单态 PB 入口: JAX 数组 -> 电势场 (2.0 设计稿 §数据流和接口)。

两条路:
  * make_potential_solver / solve_potential: 从原子数组自己构图 (现有 JAXPBSA 表面模型);
  * problem_from_maps: 直接给离散图 (电荷密度、三个面介电、κ̄²、壳层), 供 APBS 图注入与对拍。
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .assemble import assemble_solvent, make_statics, solvent_config
from .charges import inside_mask, source_term
from .grid import GridSpec
from .observables import atom_potentials, state_energy_kT
from .single_state import PBProblem, SolveConfig, check_shapes, solve_state


def problem_from_maps(grid: GridSpec, rho, eps_x, eps_y, eps_z, kbar2=None, u_bc=None) -> PBProblem:
    """rho: e/Å³ 节点电荷密度; eps_*: 面介电 (JAX 布局, 见 PBProblem); kbar2 缺省为 0; u_bc 缺省为零壳层。"""
    rho = jnp.asarray(rho)
    dt = rho.dtype
    z = jnp.zeros(grid.shape, dt)
    prob = PBProblem(source_term(rho, grid), jnp.asarray(eps_x, dt), jnp.asarray(eps_y, dt),
                     jnp.asarray(eps_z, dt), z if kbar2 is None else jnp.asarray(kbar2, dt),
                     z if u_bc is None else jnp.asarray(u_bc, dt))
    check_shapes(prob, grid)
    return prob


def make_potential_solver(grid: GridSpec, radii, params, boundary: str = "zero",
                          cfg: SolveConfig | None = None):
    st = make_statics(grid, radii, params)
    cfg = cfg if cfg is not None else solvent_config(st, params)

    @jax.jit
    def fn(coords, q, radii_arr):
        prob, _ = assemble_solvent(coords, q, radii_arr, st, params, boundary=boundary)
        sol = solve_state(prob, grid, cfg)
        ok = inside_mask(coords, grid)
        return {"u": sol.u, "iters": sol.iters, "relres": sol.relres,
                "converged": sol.converged,
                "atom_potential": atom_potentials(sol.u, coords, grid),
                "energy_kT": state_energy_kT(sol.u, coords, q, grid),
                "n_atoms_outside": jnp.sum(~ok),
                "charge_assigned": jnp.sum(jnp.where(ok, q, 0.0)),
                "charge_input": jnp.sum(q)}

    return fn


def solve_potential(coords, q, radii, grid: GridSpec, params=None, boundary: str = "zero",
                    cfg: SolveConfig | None = None) -> dict:
    from .energy import PBParams
    params = params if params is not None else PBParams()
    return make_potential_solver(grid, radii, params, boundary, cfg)(coords, q, radii)
