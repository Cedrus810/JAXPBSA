#!/usr/bin/env python
"""Freeze the Phase 4.3 PB problem set and fp64 reference solutions."""
import argparse
import json
import os
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np

import jaxpbsa
from jaxpbsa.openmm_io import load_canonical
from jaxpbsa.pb import PBParams, make_grid
from jaxpbsa.pb.assemble import assemble_solvent, make_statics
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig, solve_state

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(ROOT, "experiments", "2026-12-03_jaxpbsa2_frozen_problems")


def _geometries():
    d = load_canonical(root=ROOT)
    ligand = np.asarray(d["ligand_idx"])
    yield "ion", np.array([[0.13, 0.07, 0.21]]), np.array([1.0]), np.array([2.0]), "small"
    yield "dipole", np.array([[-2.0, 0.13, 0.07], [2.0, -0.11, 0.05]]), \
        np.array([1.0, -1.0]), np.array([1.8, 1.8]), "small"
    yield "s4_ligand", np.asarray(d["positions_A"])[ligand], np.asarray(d["charge"])[ligand], \
        np.asarray(d["radii"])[ligand], "ligand"
    yield "s4_complex", np.asarray(d["positions_A"]), np.asarray(d["charge"]), \
        np.asarray(d["radii"]), "complex"


def _grid(kind, coords):
    if kind == "small":
        return GridSpec(origin=(-16.0, -16.0, -16.0), shape=(65, 65, 65), h=0.5)
    if kind == "ligand":
        center = 0.5 * (coords.min(axis=0) + coords.max(axis=0))
        origin = tuple(float(center[i] - 24.0) for i in range(3))
        return GridSpec(origin=origin, shape=(97, 97, 97), h=0.5)
    return make_grid(coords[None], 0.5, padding=20.0)


def _cases():
    for name, coords, q, radii, kind in _geometries():
        if kind == "complex":
            yield name, coords, q, radii, kind, 1, 0.15
        else:
            for eps_in in (1, 2, 4):
                for salt in (0.0, 0.15):
                    yield name, coords, q, radii, kind, eps_in, salt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    jaxpbsa.set_precision(64)
    manifest = {"dtype": "float32", "reference_dtype": "float64", "reference_tol": 1e-12,
                "surface": "binary", "swin": 0.0, "cases": []}
    total_bytes = 0
    for name, coords, q, radii, kind, eps_in, salt in _cases():
        case = f"{name}_eps{eps_in}_salt{salt:g}"
        path = os.path.join(args.out, case + ".npz")
        if args.skip_existing and os.path.exists(path):
            print("skip", case, flush=True)
            continue
        grid = _grid(kind, coords)
        params = PBParams(eps_in=float(eps_in), eps_out=78.54, ionic_strength_M=float(salt),
                          surface="binary", swin=0.0, precond="mg", mg_coarse="dense",
                          tol=1e-12, max_iter=20000)
        st = make_statics(grid, radii, params)
        t0 = time.perf_counter()
        problem, _ = jax.jit(lambda c, qq, rr: assemble_solvent(c, qq, rr, st, params))(
            jnp.asarray(coords), jnp.asarray(q), jnp.asarray(radii))
        jax.block_until_ready(problem.b)
        assemble_s = time.perf_counter() - t0
        cfg = SolveConfig(method="pcg", tol=1e-12, max_iter=20000, use_mg=True,
                          mg_coarse="dense", mg_dense_max_n=1024)
        t0 = time.perf_counter()
        ref = jax.jit(lambda p: solve_state(p, grid, cfg))(problem)
        jax.block_until_ready(ref.u)
        solve_s = time.perf_counter() - t0
        if not bool(ref.converged):
            raise RuntimeError(f"{case}: reference solve failed, relres={float(ref.relres)}")
        arrays = {k: np.asarray(getattr(problem, k), dtype=np.float32)
                  for k in ("b", "eps_x", "eps_y", "eps_z", "kbar2", "u_bc")}
        arrays.update({
            "origin": np.asarray(grid.origin, dtype=np.float64),
            "shape": np.asarray(grid.shape, dtype=np.int32),
            "h": np.asarray(grid.h, dtype=np.float64),
            "coords": np.asarray(coords, dtype=np.float64),
            "q": np.asarray(q, dtype=np.float64),
            "radii": np.asarray(radii, dtype=np.float64),
            "u_ref": np.asarray(ref.u, dtype=np.float64),
            "iters_ref": np.asarray(ref.iters, dtype=np.int32),
            "relres_ref": np.asarray(ref.relres, dtype=np.float64),
        })
        np.savez(path, **arrays)
        size = os.path.getsize(path)
        total_bytes += size
        row = {"name": case, "file": os.path.relpath(path, ROOT), "bytes": size,
               "grid_shape": list(grid.shape), "h": grid.h, "eps_in": eps_in, "salt": salt,
               "n_atoms": int(len(q)), "assemble_s": assemble_s, "reference_solve_s": solve_s,
               "reference_iters": int(ref.iters), "reference_relres": float(ref.relres)}
        manifest["cases"].append(row)
        manifest["total_bytes"] = total_bytes
        with open(os.path.join(args.out, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=1)
        print(json.dumps(row), flush=True)
    print(f"total_bytes={total_bytes} ({total_bytes / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
