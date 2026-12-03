#!/usr/bin/env python
"""Record the isolated-dipole net-force diagnostic required by Phase 4.2."""
import json
import os
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax.numpy as jnp
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import jaxpbsa
from jaxpbsa.pb import PBParams, make_force_solver, make_grid

OUT_DIR = os.path.join(ROOT, "experiments", "2026-12-03_jaxpbsa2_forces")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    jaxpbsa.set_precision(64)
    coords = np.array([[-0.7, 0.11, 0.09], [0.8, -0.13, 0.05]], dtype=np.float64)
    q = np.array([1.0, -1.0], dtype=np.float64)
    radii = np.array([1.8, 1.8], dtype=np.float64)
    params = PBParams(surface="gaussian", gauss_selfcorr=False, ionic_strength_M=0.0,
                      swin=0.0, tol=1e-9, max_iter=5000, precond="jacobi", ref_solver="pcg")
    rows = []
    for h in (1.0, 0.5, 0.25):
        grid = make_grid(coords[None], h, padding=8.0)
        fn = make_force_solver(grid, radii, params, chgm="spl2",
                               boundary="zero", reference_boundary="zero")
        t0 = time.perf_counter()
        out = fn(jnp.asarray(coords), jnp.asarray(q), jnp.asarray(radii))
        elapsed = time.perf_counter() - t0
        force = np.asarray(out["force_kcal_mol_A"])
        atom_norm = np.linalg.norm(force, axis=1)
        row = {
            "h": h,
            "grid_shape": list(grid.shape),
            "seconds_first_call": elapsed,
            "energy_kcal_mol": float(out["energy_kcal_mol"]),
            "force_kcal_mol_A": force.tolist(),
            "net_force_kcal_mol_A": force.sum(axis=0).tolist(),
            "max_atom_force_kcal_mol_A": float(atom_norm.max()),
            "net_over_max": float(np.linalg.norm(force.sum(axis=0)) / atom_norm.max()),
            "iters_solvent": int(out["iters_solvent"]),
            "iters_ref": int(out["iters_ref"]),
            "converged": bool(out["converged"]),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open(os.path.join(OUT_DIR, "translation.json"), "w") as f:
        json.dump({"model": "gaussian", "chgm": "spl2", "boundary": "zero",
                   "reference_boundary": "zero", "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
