"""energy+forces / HVP 总时间：新（coulomb_fast）vs 旧（_blocked_atom_sum + jvp），同一进程，S4 复合物 fp32。

旧写法通过 monkeypatch 恢复（只在本脚本内）。顺序：new, old, new, old，各取 5 次中位数。
"""
import json
import math
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/home/ruigengji/JAXPBSA/scripts")
from benchmark_v3 import _systems  # noqa: E402

import jaxpbsa.functional.lower  # noqa: E402,F401
from jaxpbsa.constants import BJERRUM_VAC  # noqa: E402
from jaxpbsa.engine import Engine, System, pb_model  # noqa: E402
from jaxpbsa.pb.single_state import SolveConfig  # noqa: E402

L = sys.modules["jaxpbsa.functional.lower"]
NEW = (L.coulomb_sum, L.Lowered.exterior_energy)


def old_coulomb_sum(points, coords, q):
    return L._blocked_atom_sum(points, coords, q, jnp.zeros_like(q), 0.0)


def old_exterior(self, coords, q, radii):
    if self.model.boundary == "zero":
        return jnp.zeros((), coords.dtype)
    tot = jnp.zeros((), coords.dtype)
    for pts, w, nrm in self._faces:
        pts, w, nrm = (x.astype(coords.dtype) for x in (pts, w, nrm))
        g, dg = jax.jvp(lambda p: self.boundary_values(p, coords, q, radii), (pts,), (jnp.broadcast_to(nrm, pts.shape),))
        tot = tot + jnp.sum(w * (-g * self.model.eps_out * dg))
    return tot / (8.0 * math.pi * BJERRUM_VAC)


def timed(fn, *a, n=5):
    jax.block_until_ready(fn(*a))
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*a))
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)) * 1e3


(sys0, grid), = _systems({"large"}).values()
dt = jnp.float32
sysm = System.create(jnp.asarray(sys0.positions, dt), jnp.asarray(sys0.charges, dt), jnp.asarray(sys0.radii, dt))
t = jnp.asarray(np.random.default_rng(0).normal(size=sysm.positions.shape), dt)
out = {"device": str(jax.devices()[0]), "runs": []}
res = {}
for ver in ("new", "old", "new", "old"):
    if ver == "new":
        L.coulomb_sum, L.Lowered.exterior_energy = NEW
    else:
        L.coulomb_sum, L.Lowered.exterior_energy = old_coulomb_sum, old_exterior
    eng = Engine(pb_model(1.0, 78.54, salt_molar=0.15, boundary="sdh"), grid, float(np.max(np.asarray(sys0.radii))),
                 SolveConfig(tol=1e-5, use_mg=True), dtype=dt)
    ef, hv = jax.jit(eng.energy_and_forces), jax.jit(eng.hvp)
    o = ef(sysm)
    rec = {"ver": ver, "ef_ms": timed(ef, sysm), "hvp_ms": timed(hv, sysm, t), "energy": float(o["energy"]),
           "iterations": [int(x) for x in o["iterations"]]}
    res.setdefault(ver, []).append(np.asarray(o["forces"]))
    out["runs"].append(rec)
    print(rec, flush=True)
f_new, f_old = res["new"][0], res["old"][0]
out["force_rel_diff_new_vs_old"] = float(np.abs(f_new - f_old).max() / np.abs(f_old).max())
print(out["force_rel_diff_new_vs_old"])
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "diag_total_183.json"), "w"), indent=1)
