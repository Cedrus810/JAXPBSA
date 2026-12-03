#!/usr/bin/env python
"""Split the S4 ligand surface_maps stage before choosing the next CUDA kernel."""
import json
import os
import statistics
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import jaxpbsa
from jaxpbsa.constants import debye_kappa2
from jaxpbsa.openmm_io import load_canonical
from jaxpbsa.pb import PBParams, make_grid
from jaxpbsa.pb.assemble import make_statics
from jaxpbsa.pb.surface import build_maps, dilate, erode, harmonic_smooth, rasterize_spheres


def med(fn, *args, reps=7):
    jax.block_until_ready(fn(*args))
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        jax.block_until_ready(fn(*args))
        ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3


def main():
    d = load_canonical(root=ROOT)
    xyz, q, r = (np.asarray(d[k]) for k in ("positions_A", "charge", "radii"))
    lig = np.asarray(d["ligand_idx"])
    xyz, q, r = xyz[lig], q[lig], r[lig]
    grid = make_grid(xyz[None], 0.25, padding=8.0)
    p = PBParams(precond="mg")
    st = make_statics(grid, r, p)
    dt = jaxpbsa.dtype()
    c, rr = jnp.asarray(xyz, dt), jnp.asarray(r, dt)
    k2 = debye_kappa2(p.ionic_strength_M, p.eps_out, p.temperature_K)

    vdw = jax.jit(lambda c, rr: rasterize_spheres(c, rr, grid, st.raster_offsets))(c, rr)
    opened = jax.jit(lambda m: dilate(m, st.probe_offsets))(vdw)
    ses = jax.jit(lambda m: erode(m, st.probe_offsets))(opened)
    ion = jax.jit(lambda m: dilate(m, st.ion_offsets))(ses)
    eps = jnp.where(ses, p.eps_in, p.eps_out).astype(dt)
    smooth = jax.jit(lambda e: harmonic_smooth(e, st.smooth_offsets, p.eps_out))(eps)

    out = {
        "grid_shape": list(grid.shape),
        "n_atoms": len(r),
        "offsets": {k: int(getattr(st, k).shape[0]) for k in
                    ("raster_offsets", "probe_offsets", "ion_offsets", "smooth_offsets")},
        "rasterize_ms": med(jax.jit(lambda c, rr: rasterize_spheres(c, rr, grid, st.raster_offsets)), c, rr),
        "dilate_probe_ms": med(jax.jit(lambda m: dilate(m, st.probe_offsets)), vdw),
        "erode_probe_ms": med(jax.jit(lambda m: erode(m, st.probe_offsets)), opened),
        "dilate_ion_ms": med(jax.jit(lambda m: dilate(m, st.ion_offsets)), ses),
        "harmonic_smooth_ms": med(jax.jit(lambda e: harmonic_smooth(e, st.smooth_offsets, p.eps_out)), eps),
        "build_maps_ms": med(jax.jit(lambda c, qq, rr: build_maps(
            c, rr, grid, p.eps_in, p.eps_out, p.probe_radius, p.ion_radius, k2,
            smooth_offsets=st.smooth_offsets, raster_offsets=st.raster_offsets,
            probe_offsets=st.probe_offsets, ion_offsets=st.ion_offsets)), c, q, rr),
        "smooth_bitwise_equal": bool(np.array_equal(np.asarray(smooth), np.asarray(
            jax.jit(lambda e: harmonic_smooth(e, st.smooth_offsets, p.eps_out))(eps)))),
    }
    path = os.path.join(os.path.dirname(__file__), "surface_breakdown.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
