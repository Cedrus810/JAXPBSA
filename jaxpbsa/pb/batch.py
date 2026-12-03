"""Grouped single-state PB batching (JAXPBSA 2.0 Task 3.9).

The existing :func:`solve_potential` path is unchanged.  Molecules are grouped
by ``(grid.shape, grid.h, dtype, atom_capacity)`` and padded to a static atom
capacity.  Each molecule keeps its own grid (``make_grid``); its coordinates are
translated by ``origin_common - origin_own`` so the whole group shares one
compiled solver (design doc §1.3).  The translation only changes the last bits:
2026-12-03 CPU fp64 measured max relative potential difference 1.2e-16 with
identical iteration counts (experiments/2026-12-03_jaxpbsa2_accept/).
"""
from __future__ import annotations

from dataclasses import dataclass
import time

import jax
import jax.numpy as jnp
import numpy as np

from .grid import GridSpec, make_grid
from .standalone import make_potential_solver


@dataclass(frozen=True)
class BatchGroup:
    grid: GridSpec          # common solve grid = first member's grid; shape/h are the static key
    n_cap: int
    members: tuple[int, ...]
    origins: tuple[tuple[float, float, float], ...]
    n_physical: tuple[int, ...]


def _dtype(dtype):
    try:
        dt = jnp.dtype(dtype)
    except TypeError:
        raise ValueError(f"无法识别 dtype {dtype!r}") from None
    if dt not in (jnp.float32, jnp.float64):
        raise ValueError(f"批量 PB 只支持 float32/float64, 得到 {dt}")
    return dt


def plan_batches(coords_list, h, padding=20.0, dtype=jnp.float64,
                 cap_multiple=64) -> list[BatchGroup]:
    """Build fixed grids and group molecule indices by shape/dtype/capacity."""
    if not coords_list:
        return []
    if cap_multiple <= 0:
        raise ValueError("cap_multiple 必须为正整数")
    dt = _dtype(dtype)
    grids = [make_grid(np.asarray(c, dtype=np.float64), h, padding=padding) for c in coords_list]
    buckets = {}
    for i, (c, g) in enumerate(zip(coords_list, grids)):
        n = int(np.asarray(c).shape[0])
        if n == 0:
            raise ValueError(f"分子 {i} 没有原子")
        n_cap = ((n + cap_multiple - 1) // cap_multiple) * cap_multiple
        buckets.setdefault((g.shape, g.h, dt, n_cap), []).append(i)
    groups = []
    for (shape, spacing, _, n_cap), members in buckets.items():
        first = grids[members[0]]
        groups.append(BatchGroup(
            grid=GridSpec(origin=first.origin, shape=shape, h=spacing),
            n_cap=n_cap, members=tuple(members),
            origins=tuple(grids[i].origin for i in members),
            n_physical=tuple(int(np.asarray(coords_list[i]).shape[0]) for i in members),
        ))
    return groups


#: Persistent compiled wrappers make the second identical group call report 0
#: new compilations.  One wrapper per group (common origin).
_SOLVER_CACHE = {}


def _compiled_origin_solver(grid: GridSpec, n_cap: int, params, boundary: str,
                            r_max: float, dt):
    key = (grid, n_cap, params, boundary, r_max, dt)
    fn = _SOLVER_CACHE.get(key)
    if fn is not None:
        return fn
    template_radii = jnp.full(n_cap, r_max, dtype=dt)
    single = make_potential_solver(grid, template_radii, params, boundary=boundary)
    fn = jax.jit(jax.vmap(single, in_axes=(0, 0, 0)))
    _SOLVER_CACHE[key] = fn
    return fn


def _pad_molecule(coords, q, radii, origin, n_cap: int, dt):
    c = np.asarray(coords, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    r = np.asarray(radii, dtype=np.float64)
    n = c.shape[0]
    if q.shape != (n,) or r.shape != (n,):
        raise ValueError("coords/q/radii 原子数不一致")
    pad = n_cap - n
    if pad:
        far = np.asarray(origin) - 1.0e4
        c = np.concatenate([c, np.repeat(far[None], pad, axis=0)])
        q = np.concatenate([q, np.zeros(pad)])
        r = np.concatenate([r, np.zeros(pad)])
    return jnp.asarray(c, dt), jnp.asarray(q, dt), jnp.asarray(r, dt), n


def solve_potential_batch(coords_list, q_list, radii_list, h, params=None, *,
                          padding=20.0, boundary="dh_netcharge", chunk=None,
                          dtype=jnp.float64, cap_multiple=64) -> list[dict]:
    """Solve independent molecules grouped by fixed grid shape/dtype/capacity.

    Returns the same fields as :func:`solve_potential` plus group/compile/timing
    metadata.  Padding atoms are outside the grid with zero charge and radius;
    physical zero-charge atoms keep their radius and still shape the surface.
    """
    from .energy import PBParams
    params = params if params is not None else PBParams()
    if not (len(coords_list) == len(q_list) == len(radii_list)):
        raise ValueError("coords_list/q_list/radii_list 长度必须一致")
    if not coords_list:
        return []
    dt = _dtype(dtype)
    groups = plan_batches(coords_list, h, padding, dt, cap_multiple)
    chunk = 1 if chunk is None else chunk
    if chunk <= 0:
        raise ValueError("chunk 必须为正整数")
    results = [None] * len(coords_list)
    for group_index, group in enumerate(groups):
        # 公共原点 = 组内第一个分子的网格原点; 其余分子平移 (common − own), 相对自己网格的离散不变
        common = np.asarray(group.grid.origin, dtype=np.float64)
        r_max = max(float(np.max(np.asarray(radii_list[i]))) for i in group.members)
        compiled = _compiled_origin_solver(group.grid, group.n_cap, params, boundary, r_max, dt)
        cache_before = compiled._cache_size()
        padded = []
        for slot, i in enumerate(group.members):
            shift = common - np.asarray(group.origins[slot], dtype=np.float64)
            padded.append(_pad_molecule(np.asarray(coords_list[i], dtype=np.float64) + shift,
                                        q_list[i], radii_list[i], common, group.n_cap, dt))
        coords = jnp.stack([x[0] for x in padded])
        charges = jnp.stack([x[1] for x in padded])
        radii = jnp.stack([x[2] for x in padded])
        group_seconds = 0.0
        for start in range(0, len(group.members), chunk):
            stop = min(start + chunk, len(group.members))
            t0 = time.perf_counter()
            out = compiled(coords[start:stop], charges[start:stop], radii[start:stop])
            jax.block_until_ready(out)
            group_seconds += time.perf_counter() - t0
            for local in range(stop - start):
                slot = start + local
                i = group.members[slot]
                n = padded[slot][3]
                n_padding = group.n_cap - n
                n_outside = int(out["n_atoms_outside"][local]) - n_padding
                results[i] = {
                    "u": np.asarray(out["u"][local]),
                    "iters": int(out["iters"][local]),
                    "relres": float(out["relres"][local]),
                    "converged": bool(out["converged"][local]),
                    "atom_potential": np.asarray(out["atom_potential"][local])[:n],
                    "energy_kT": float(out["energy_kT"][local]),
                    "n_atoms_outside": n_outside,
                    "charge_assigned": float(out["charge_assigned"][local]),
                    "charge_input": float(out["charge_input"][local]),
                    "group": group_index,
                    "physical_mask": (np.arange(group.n_cap) < n).tolist(),
                    "n_physical": n,
                    "n_padding": n_padding,
                    # u 的节点与分子自己的网格一一对应; 报告自己的原点
                    "grid_origin": list(group.origins[slot]),
                }
        group_compiles = compiled._cache_size() - cache_before
        seconds_per_frame = group_seconds / len(group.members)
        for i in group.members:
            results[i]["compile_count"] = group_compiles
            results[i]["seconds_per_frame"] = seconds_per_frame
    return results
