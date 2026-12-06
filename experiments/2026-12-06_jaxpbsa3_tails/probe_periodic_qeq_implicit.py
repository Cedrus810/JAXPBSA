"""周期 QEq 隐式导数探针：PeriodicQEq.make_energy 对包络版、差分、Hessian 对称性。输出 probe_periodic_qeq_implicit.json。"""
import json
import sys
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
from test_v3_m11 import _cluster  # noqa: E402

from jaxpbsa.particle import PME  # noqa: E402
from jaxpbsa.polarization import PeriodicQEq, PolModel, PolParams  # noqa: E402

out = {}
coords, groups, par = _cluster(6, seed=11)
coords = coords - coords.mean(0)
n = len(coords)
m = PolModel(True, False, "gaussian", groups)
p = PolParams.create(n, chi=par["chi"], eta=par["eta"], sigma=par["sigma"])
q0 = jnp.zeros(6)
tri = np.array([[14.0, 0, 0], [3.0, 13.5, 0], [-2.0, 4.0, 13.0]])
cb = coords + tri.sum(0) / 2

for name, pq in [("ewald_reference", PeriodicQEq(m, coulomb="ewald_reference", alpha=0.6, cutoff=6.0, n_images=3,
                                                  k_max=12, tol=1e-13)),
                 ("pme", PeriodicQEq(m, PME((48,) * 3, alpha=0.6, cutoff=6.0, order=8), tol=1e-13))]:
    t0 = time.time()
    rec = {}
    env = pq.energy_and_forces(cb, tri, p, q0)
    fe = pq.make_energy()
    c, b = jnp.asarray(cb), jnp.asarray(tri)
    e, q, st = fe(c, b, p, q0)
    rec["status"] = int(st)
    rec["energy_vs_envelope"] = abs(float(e) - float(env["energy"]))
    rec["q_vs_envelope"] = float(jnp.abs(q - env["q"]).max())
    gc, gb = jax.grad(lambda cc, bb: fe(cc, bb, p, q0)[0], argnums=(0, 1))(c, b)
    rec["grad_coords_vs_envelope_force"] = float(jnp.abs(gc + env["forces"]).max())
    rec["grad_box_vs_envelope"] = float(jnp.abs(gb - env["dE_dbox_cart"]).max())
    rec["force_scale"] = float(jnp.abs(env["forces"]).max())
    # dq*/dR 与 dq*/dbox：jvp vs 中心差分
    rng = np.random.default_rng(3)
    v = rng.standard_normal(c.shape)
    vb = np.array([[0.3, 0, 0], [0.1, -0.2, 0], [0.05, 0.1, 0.25]])
    _, dq = jax.jvp(lambda cc: fe(cc, b, p, q0)[1], (c,), (jnp.asarray(v),))
    _, dqb = jax.jvp(lambda bb: fe(c, bb, p, q0)[1], (b,), (jnp.asarray(vb),))
    h = 1e-5
    fd = (np.asarray(pq.energy_and_forces(cb + h * v, tri, p, q0)["q"])
          - np.asarray(pq.energy_and_forces(cb - h * v, tri, p, q0)["q"])) / (2 * h)
    fdb = (np.asarray(pq.energy_and_forces(cb, tri + h * vb, p, q0)["q"])
           - np.asarray(pq.energy_and_forces(cb, tri - h * vb, p, q0)["q"])) / (2 * h)
    rec["dq_dR_vs_fd"] = float(np.abs(np.asarray(dq) - fd).max())
    rec["dq_dR_scale"] = float(np.abs(fd).max())
    rec["dq_dbox_vs_fd"] = float(np.abs(np.asarray(dqb) - fdb).max())
    rec["dq_dbox_scale"] = float(np.abs(fdb).max())
    rec["dq_sum_per_group"] = float(np.abs(np.asarray(dq).reshape(6, 3).sum(1)).max())
    # HVP vs 包络力差分
    g = jax.grad(lambda cc: fe(cc, b, p, q0)[0])
    _, hv = jax.jvp(g, (c,), (jnp.asarray(v),))
    fdh = -(np.asarray(pq.energy_and_forces(cb + h * v, tri, p, q0)["forces"])
            - np.asarray(pq.energy_and_forces(cb - h * v, tri, p, q0)["forces"])) / (2 * h)
    rec["hvp_vs_fd"] = float(np.abs(np.asarray(hv) - fdh).max())
    rec["hvp_scale"] = float(np.abs(fdh).max())
    # 前 2 个分子（18 维）的 Hessian 块对称性
    idx = 18
    cols = []
    for k in range(idx):
        e_k = np.zeros(c.size)
        e_k[k] = 1.0
        cols.append(np.asarray(jax.jvp(g, (c,), (jnp.asarray(e_k.reshape(c.shape)),))[1]).ravel()[:idx])
    H = np.array(cols).T
    rec["hessian_block_asym"] = float(np.abs(H - H.T).max())
    rec["hessian_block_scale"] = float(np.abs(H).max())
    rec["seconds"] = time.time() - t0
    out[name] = rec
    print(name, json.dumps(rec, indent=1), flush=True)

(Path(__file__).parent / "probe_periodic_qeq_implicit.json").write_text(json.dumps(out, indent=1))
