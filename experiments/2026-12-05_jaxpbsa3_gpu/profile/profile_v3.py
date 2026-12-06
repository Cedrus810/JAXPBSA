"""3.0 energy+forces 分阶段计时（S4 复合物，fp32 tol 1e-5）。每阶段单独 jit，block_until_ready，5 次取中位数。

    python profile_v3.py --out profile.json [--dtype float32]
"""
import argparse
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.pb.grid import make_grid
from jaxpbsa.pb.single_state import SolveConfig

ROOT = "/home/ruigengji/JAXPBSA"


def timed(fn, *a, n=5):
    jax.block_until_ready(fn(*a))
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*a))
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)) * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--mg", action="store_true", help="SolveConfig(use_mg=True)（2.0 帧求解器的默认）")
    a = ap.parse_args()
    dt = jnp.float32 if a.dtype == "float32" else jnp.float64
    from jaxpbsa.openmm_io import load_canonical
    d = load_canonical(root=ROOT)
    pos_a, q, rad_a = (np.asarray(d[k]) for k in ("positions_A", "charge", "radii"))
    g = make_grid(pos_a[None], 0.5, padding=20.0)
    grid = Grid(tuple(x / 10 for x in g.origin), g.shape, g.h / 10)
    sysm = System.from_angstrom(pos_a, q, rad_a)
    sysm = System.create(jnp.asarray(sysm.positions, dt), jnp.asarray(sysm.charges, dt), jnp.asarray(sysm.radii, dt))
    model = pb_model(1.0, 78.54, salt_molar=0.15, boundary="sdh")
    eng = Engine(model, grid, float(rad_a.max()) / 10, SolveConfig(tol=1e-5 if dt == jnp.float32 else 1e-6, max_iter=20000, use_mg=a.mg), dtype=dt)
    c, qq, r = eng._internal(sysm)
    Ls, Lr = eng._ls, eng._lr
    res = {"backend": jax.default_backend(), "device": str(jax.devices()[0]), "dtype": a.dtype, "grid": list(g.shape),
           "n_atoms": int(len(q)), "use_mg": a.mg, "stages_ms": {}}
    o = jax.jit(eng.energy_and_forces)(sysm)
    res["iterations"] = [int(x) for x in (eng._ls.solve(eng._ls.fields(c, qq, r), eng.solver).iterations,
                                          eng._lr.solve(eng._lr.fields(c, qq, r), eng.solver).iterations)]
    res["status"] = [int(x) for x in o["status"]]
    st = res["stages_ms"]
    st["total_energy_and_forces"] = timed(jax.jit(eng.energy_and_forces), sysm)
    st["fields_solvent"] = timed(jax.jit(Ls.fields), c, qq, r)
    st["fields_reference"] = timed(jax.jit(Lr.fields), c, qq, r)
    st["boundary_solvent_sdh"] = timed(jax.jit(Ls.boundary), c, qq, r)
    st["boundary_reference_coulomb"] = timed(jax.jit(Lr.boundary), c, qq, r)
    fs, fr = jax.jit(Ls.fields)(c, qq, r), jax.jit(Lr.fields)(c, qq, r)
    st["solve_solvent"] = timed(jax.jit(lambda f: Ls.solve(f, eng.solver).u), fs)
    st["solve_reference"] = timed(jax.jit(lambda f: Lr.solve(f, eng.solver).u), fr)
    st["exterior_solvent"] = timed(jax.jit(Ls.exterior_energy), c, qq, r)
    st["exterior_reference"] = timed(jax.jit(Lr.exterior_energy), c, qq, r)
    us = jax.jit(lambda f: Ls.solve(f, eng.solver).u)(fs)
    ur = jax.jit(lambda f: Lr.solve(f, eng.solver).u)(fr)
    st["grad_energy_solvent_fixed_u"] = timed(jax.jit(jax.grad(lambda x: Ls.energy(us, Ls.fields(x, qq, r)))), c)
    st["grad_energy_reference_fixed_u"] = timed(jax.jit(jax.grad(lambda x: Lr.energy(ur, Lr.fields(x, qq, r)))), c)
    st["grad_exterior_solvent"] = timed(jax.jit(jax.grad(lambda x: Ls.exterior_energy(x, qq, r))), c)
    st["grad_exterior_reference"] = timed(jax.jit(jax.grad(lambda x: Lr.exterior_energy(x, qq, r))), c)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
