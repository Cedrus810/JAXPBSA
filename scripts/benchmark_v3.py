#!/usr/bin/env python
"""JAXPBSA 3.0 基准（总稿 §16.3）：小 / 中体系的冷编译、稳态 energy+forces、稳态 HVP、迭代数、残差。

    JAX_PLATFORMS=cpu python scripts/benchmark_v3.py --out experiments/<日期>_v3_bench/benchmark.json [--systems small,medium,large]
        [--dtype float64|float32] [--ref-json <同体系 float64 结果>]

--dtype float32 是 Fast32（总稿 §15.3），容差用 --tol（建议 1e-5）；给 --ref-json 时记录对 fp64 的能量/力误差。

模型：spl4 电荷 + spl4 表面（w=0.03 nm），ε_in=1、ε_out=78.54，0.15 M 线性盐，溶剂 sdh / 参考 coulomb，fp64。
GPU 计时须显式等待设备（block_until_ready）；CPU 上 peak_bytes 为 null（JAX CPU 不提供 memory_stats）。
"""
import argparse
import json
import os
import platform
import time

import jax
import jax.numpy as jnp
import numpy as np

from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.pb.grid import make_grid
from jaxpbsa.pb.single_state import SolveConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _systems(names):
    out = {}
    if "small" in names:
        pos = np.array([[-0.2, 0.013, 0.007], [0.2, -0.011, 0.005]])
        out["small_dipole"] = (System.create(pos, [1.0, -0.6], [0.18, 0.16]),
                               Grid((-0.8, -0.8, -0.8), (33, 33, 33), 0.05))
    if names & {"medium", "large"}:
        from jaxpbsa.openmm_io import load_canonical
        d = load_canonical(root=ROOT)
        pos_a, q, rad_a = (np.asarray(d[k]) for k in ("positions_A", "charge", "radii"))
        if "medium" in names:
            lig = np.asarray(d["ligand_idx"])
            c = pos_a[lig]
            center = 0.5 * (c.min(0) + c.max(0))
            out["medium_s4_ligand"] = (System.from_angstrom(c, q[lig], rad_a[lig]),
                                       Grid(tuple(float(x - 24.0) / 10 for x in center), (97, 97, 97), 0.05))
        if "large" in names:
            g = make_grid(pos_a[None], 0.5, padding=20.0)
            out["large_s4_complex"] = (System.from_angstrom(pos_a, q, rad_a),
                                       Grid(tuple(x / 10 for x in g.origin), g.shape, g.h / 10))
    return out


def _timed(fn, *args):
    t0 = time.perf_counter()
    o = fn(*args)
    jax.block_until_ready(o)
    return o, time.perf_counter() - t0


def _peak():
    try:
        st = jax.devices()[0].memory_stats()
        return None if st is None else int(st.get("peak_bytes_in_use", 0))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--systems", default="small,medium")
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--dtype", default="float64", choices=("float64", "float32"))
    ap.add_argument("--ref-json", default=None)
    ap.add_argument("--no-mg", action="store_true", help="关闭 MG 预条件（Jacobi PCG；2026-12-05 前的基准用的是它）")
    ap.add_argument("--save-forces", action="store_true", help="把力写进 JSON（供 fp32 对照）")
    a = ap.parse_args()
    dt = jnp.float64 if a.dtype == "float64" else jnp.float32
    ref = json.load(open(a.ref_json))["systems"] if a.ref_json else {}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    model = pb_model(1.0, 78.54, salt_molar=0.15, boundary="sdh")
    cfg = SolveConfig(tol=a.tol, max_iter=20000, use_mg=not a.no_mg)
    res = {"backend": jax.default_backend(), "device": str(jax.devices()[0]), "host": platform.node(),
           "jax": jax.__version__, "tol": a.tol, "dtype": a.dtype, "use_mg": not a.no_mg, "model_id": model.model_id(), "systems": {}}
    for name, (sysm, grid) in _systems(set(a.systems.split(","))).items():
        rmax = float(np.max(np.asarray(sysm.radii)))
        eng = Engine(model, grid, rmax, cfg, dtype=dt)
        res["precision"] = eng.precision()
        sysm = System.create(jnp.asarray(sysm.positions, dt), jnp.asarray(sysm.charges, dt),
                             jnp.asarray(sysm.radii, dt), sysm.atom_mask)
        ef = jax.jit(eng.energy_and_forces)
        hv = jax.jit(eng.hvp)
        t = jnp.asarray(np.random.default_rng(0).normal(size=sysm.positions.shape), dt)
        o, cold = _timed(ef, sysm)
        warm = [_timed(ef, sysm)[1] for _ in range(a.repeats)]
        _, hcold = _timed(hv, sysm, t)
        hwarm = [_timed(hv, sysm, t)[1] for _ in range(a.repeats)]
        row = {"n_atoms": int(sysm.n_atoms), "grid": list(grid.shape), "spacing_nm": grid.spacing_nm,
               "energy_kJ_mol": float(o["energy"]), "grad_valid": bool(o["grad_valid"]),
               "status": [int(x) for x in o["status"]],
               "relative_residual": [float(x) for x in o["relative_residual"]],
               "iterations": [int(x) for x in o["iterations"]],
               "energy_forces_cold_s": cold, "energy_forces_warm_median_s": float(np.median(warm)),
               "energy_forces_warm_s": warm, "hvp_cold_s": hcold, "hvp_warm_median_s": float(np.median(hwarm)),
               "hvp_warm_s": hwarm, "peak_bytes": _peak(),
               "energy_dtype": str(o["energy"].dtype), "forces_dtype": str(o["forces"].dtype)}
        f = np.asarray(o["forces"], float)
        if a.save_forces:
            row["forces_kJ_mol_nm"] = f.tolist()
        if name in ref and "forces_kJ_mol_nm" in ref[name]:
            fr = np.asarray(ref[name]["forces_kJ_mol_nm"])
            row["vs_ref"] = {"rel_E": abs(row["energy_kJ_mol"] - ref[name]["energy_kJ_mol"]) / abs(ref[name]["energy_kJ_mol"]),
                             "max_abs_dF": float(np.abs(f - fr).max()),
                             "rel_dF_over_maxF": float(np.abs(f - fr).max() / np.abs(fr).max())}
        res["systems"][name] = row
        print(name, json.dumps(row), flush=True)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
