"""库仑边界闭式导数（functional/coulomb_fast.py）对现写法（lower._blocked_atom_sum + jvp）：取值、梯度、HVP、计时。

    python bench_coulomb_fast.py --systems medium --dtype float64 --out check_cpu_f64.json
    python bench_coulomb_fast.py --systems large --dtype float32 --out bench_183_f32.json
"""
import argparse
import json
import math
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

ROOT = "/home/ruigengji/JAXPBSA"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from benchmark_v3 import _systems  # noqa: E402

from jaxpbsa.constants import BJERRUM_VAC  # noqa: E402
from jaxpbsa.engine import Engine, System, pb_model  # noqa: E402
from jaxpbsa.functional.coulomb_fast import coulomb_sum, make_exterior  # noqa: E402
from jaxpbsa.functional.lower import _blocked_atom_sum  # noqa: E402
from jaxpbsa.pb.single_state import SolveConfig  # noqa: E402


def timed(fn, *a, n=5):
    jax.block_until_ready(fn(*a))
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*a))
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)) * 1e3


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--systems", default="medium")
    ap.add_argument("--dtype", default="float64")
    ap.add_argument("--no-hvp", action="store_true")
    a = ap.parse_args()
    if a.dtype == "float64":
        jax.config.update("jax_enable_x64", True)
    dt = jnp.float64 if a.dtype == "float64" else jnp.float32
    res = {"backend": jax.default_backend(), "device": str(jax.devices()[0]), "dtype": a.dtype, "systems": {}}
    model = pb_model(1.0, 78.54, salt_molar=0.15, boundary="sdh")
    for name, (sysm, grid) in _systems(set(a.systems.split(","))).items():
        eng = Engine(model, grid, float(np.max(np.asarray(sysm.radii))), SolveConfig(tol=1e-6, use_mg=True), dtype=dt)
        sysm = System.create(jnp.asarray(sysm.positions, dt), jnp.asarray(sysm.charges, dt), jnp.asarray(sysm.radii, dt))
        c, q, r = eng._internal(sysm)
        Lr = eng._lr
        A = BJERRUM_VAC / Lr.model.eps_in
        pts = Lr.shell_xyz.astype(dt)
        cvec = jnp.asarray(np.random.default_rng(1).standard_normal(pts.shape[0]), dt)
        tan = jnp.asarray(np.random.default_rng(2).standard_normal(c.shape), dt)
        old_shell = lambda x, qq: jnp.dot(cvec, A * _blocked_atom_sum(pts, x, qq, r, 0.0))  # noqa: E731
        new_shell = lambda x, qq: jnp.dot(cvec, A * coulomb_sum(pts, x, qq))  # noqa: E731
        old_ext = lambda x, qq: Lr.exterior_energy(x, qq, r)  # noqa: E731
        wt = make_exterior(Lr._faces)
        pref = -Lr.model.eps_out * A * A / (8.0 * math.pi * BJERRUM_VAC)
        new_ext = lambda x, qq: pref * wt(x, qq)  # noqa: E731
        row = {"n_atoms": int(c.shape[0]), "n_shell": int(pts.shape[0]),
               "n_face": int(sum(f[0].shape[0] for f in Lr._faces)), "ms": {}, "rel_diff": {}}
        vals = {}
        for tag, fo, fn in (("shell", old_shell, new_shell), ("exterior", old_ext, new_ext)):
            for ver, f in (("old", fo), ("new", fn)):
                v = jax.jit(f)
                g = jax.jit(jax.grad(f, argnums=(0, 1)))
                vals[(tag, ver, "value")] = v(c, q)
                vals[(tag, ver, "grad")] = g(c, q)
                row["ms"][f"{tag}_{ver}_value"] = timed(v, c, q)
                row["ms"][f"{tag}_{ver}_grad"] = timed(g, c, q)
                if not a.no_hvp:
                    h = jax.jit(lambda x, qq: jax.jvp(lambda y: jax.grad(f)(y, qq), (x,), (tan,))[1])
                    vals[(tag, ver, "hvp")] = h(c, q)
                    row["ms"][f"{tag}_{ver}_hvp"] = timed(h, c, q)
            row["rel_diff"][f"{tag}_value"] = rel(vals[(tag, "new", "value")], vals[(tag, "old", "value")])
            row["rel_diff"][f"{tag}_grad_coords"] = rel(vals[(tag, "new", "grad")][0], vals[(tag, "old", "grad")][0])
            row["rel_diff"][f"{tag}_grad_q"] = rel(vals[(tag, "new", "grad")][1], vals[(tag, "old", "grad")][1])
            if not a.no_hvp:
                row["rel_diff"][f"{tag}_hvp"] = rel(vals[(tag, "new", "hvp")], vals[(tag, "old", "hvp")])
        row["shell_values_bitwise_equal"] = bool(jnp.array_equal(coulomb_sum(pts, c, q), _blocked_atom_sum(pts, c, q, r, 0.0)))
        res["systems"][name] = row
        print(name, json.dumps(row, indent=1), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
