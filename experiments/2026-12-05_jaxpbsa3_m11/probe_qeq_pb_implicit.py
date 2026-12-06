"""QEq + 线性 PB（隐式版）：能量/电荷 vs 包络版；dq*/dR vs 差分；HVP vs 力差分。181 CPU fp64。"""
import json
import time

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from common import cluster
from jaxpbsa.functional import LinearSalt, PBModel
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig
from jaxpbsa.polarization import PolModel, PolParams, make_qeq_pb
from jaxpbsa.polarization.pb_coupling import make_qeq_pb_implicit

coords, groups, par = cluster(1, seed=9, radius=1.0)
coords = coords - coords.mean(0)
n = len(coords)
radii = np.where(np.arange(n) % 3 == 0, 1.6, 1.1)
grid = GridSpec((-8., -8., -8.), (33, 33, 33), 0.5)
cfg = SolveConfig(tol=1e-12, max_iter=20000, use_mg=True)
pbm = PBModel(eps_in=1.0, electrolyte=LinearSalt(0.15), boundary="sdh")
m = PolModel(True, False, "gaussian", groups)
p = PolParams.create(n, chi=par["chi"], eta=par["eta"], sigma=par["sigma"])
Q = jnp.asarray([0.2])
out = {}
env = make_qeq_pb(m, pbm, grid, float(radii.max()), cfg, tol=1e-12)(jnp.asarray(coords), jnp.asarray(radii), p, Q)
imp = make_qeq_pb_implicit(m, pbm, grid, float(radii.max()), cfg, tol=1e-12)
c = jnp.asarray(coords)
r = jnp.asarray(radii)
t0 = time.perf_counter()
e, q, st = imp(c, r, p, Q)
out["forward_s"] = time.perf_counter() - t0
out["status"] = int(st)
out["dE_vs_envelope"] = abs(float(e) - float(env["energy"]))
out["dq_vs_envelope"] = float(np.abs(np.asarray(q) - np.asarray(env["q"])).max())
efn = lambda x: imp(x, r, p, Q)[0]  # noqa: E731
t0 = time.perf_counter()
g = jax.grad(efn)(c)
out["grad_s"] = time.perf_counter() - t0
out["grad_vs_envelope_forces"] = float(np.abs(np.asarray(g) + np.asarray(env["forces"])).max())
t = jnp.asarray(np.random.default_rng(0).normal(size=c.shape))
d = 1e-5
t0 = time.perf_counter()
_, qdot = jax.jvp(lambda x: imp(x, r, p, Q)[1], (c,), (t,))
out["jvp_s"] = time.perf_counter() - t0
qfd = (np.asarray(imp(c + d * t, r, p, Q)[1]) - np.asarray(imp(c - d * t, r, p, Q)[1])) / (2 * d)
out["dq_dR_vs_fd"] = float(np.abs(np.asarray(qdot) - qfd).max())
out["max_abs_qdot"] = float(np.abs(np.asarray(qdot)).max())
print(json.dumps(out, indent=1), flush=True)
t0 = time.perf_counter()
_, hv = jax.jvp(jax.grad(efn), (c,), (t,))
out["hvp_s"] = time.perf_counter() - t0
envf = make_qeq_pb(m, pbm, grid, float(radii.max()), cfg, tol=1e-12)
fp = np.asarray(envf(c + d * t, r, p, Q)["forces"])
fm = np.asarray(envf(c - d * t, r, p, Q)["forces"])
out["hvp_vs_force_fd"] = float(np.abs(np.asarray(hv) + (fp - fm) / (2 * d)).max())
out["max_abs_hvp"] = float(np.abs(np.asarray(hv)).max())
print(json.dumps(out, indent=1))
json.dump(out, open("probe_qeq_pb_implicit.json", "w"), indent=1)
