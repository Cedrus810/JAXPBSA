"""周期 QEq：PME vs 稠密 Ewald 参考；大盒真空极限 → 开放边界 QEq；力与晶胞导数 vs 差分。181 CPU fp64。"""
import json
import time

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from common import cluster
from jaxpbsa.engine.result import STATUS_NAMES
from jaxpbsa.particle import PME
from jaxpbsa.polarization import PeriodicQEq, PolModel, PolParams, solve

out = {}
coords, groups, par = cluster(6, seed=11)
coords = coords - coords.mean(0)
n = len(coords)
m = PolModel(True, False, "gaussian", groups)
p = PolParams.create(n, chi=par["chi"], eta=par["eta"], sigma=par["sigma"])
Q = jnp.zeros(6)
TRI = np.array([[14.0, 0, 0], [3.0, 13.5, 0], [-2.0, 4.0, 13.0]])
c_box = coords + TRI.sum(0) / 2  # 放到盒子中间

# 1) PME vs 稠密 Ewald 参考（同一近程修正、同一截断）
ref = PeriodicQEq(m, coulomb="ewald_reference", alpha=0.6, cutoff=6.0, n_images=3, k_max=12, tol=1e-13)
dref = ref.dense_reference(c_box, TRI, p, Q)
rref = ref.energy_and_forces(c_box, TRI, p, Q)
out["ref_cg_vs_dense"] = float(np.abs(np.asarray(rref["q"]) - dref["q"]).max())
for K_, order in ((32, 6), (48, 8)):
    pq = PeriodicQEq(m, PME((K_,) * 3, alpha=0.6, cutoff=6.0, order=order), tol=1e-13)
    t0 = time.perf_counter()
    r = pq.energy_and_forces(c_box, TRI, p, Q)
    out[f"pme_K{K_}_p{order}"] = {"status": STATUS_NAMES[int(r["status"])], "iters": int(r["iterations"]),
                                  "max_dq_vs_ref": float(np.abs(np.asarray(r["q"]) - dref["q"]).max()),
                                  "rel_E_vs_ref": abs(float(r["energy"]) - dref["energy"]) / abs(dref["energy"]),
                                  "max_dF_vs_ref": float(np.abs(np.asarray(r["forces"]) - np.asarray(rref["forces"])).max()),
                                  "max_abs_F": float(np.abs(np.asarray(rref["forces"])).max()),
                                  "erfc_tail_bound": r["erfc_tail_bound"], "overflow": bool(r["overflow"]),
                                  "group_charge_err": float(np.abs(np.asarray(r["q"]).reshape(6, 3).sum(1)).max()),
                                  "wall_s": time.perf_counter() - t0}
print(json.dumps(out, indent=1), flush=True)
# 2) 力与晶胞导数 vs 中心差分（PME K48 p8）
pq = PeriodicQEq(m, PME((48,) * 3, alpha=0.6, cutoff=6.0, order=8), tol=1e-13)
r = pq.energy_and_forces(c_box, TRI, p, Q)
d = 1e-5
errs = []
for i, a in ((0, 0), (5, 1), (13, 2)):
    cp, cm = c_box.copy(), c_box.copy()
    cp[i, a] += d
    cm[i, a] -= d
    num = -(float(pq.energy_and_forces(cp, TRI, p, Q)["energy"]) - float(pq.energy_and_forces(cm, TRI, p, Q)["energy"])) / (2 * d)
    errs.append(abs(num - float(r["forces"][i, a])))
out["pme_force_vs_fd_max"] = float(max(errs))
errs = []
for a, b in ((0, 0), (1, 0), (2, 1)):
    bp, bm = TRI.copy(), TRI.copy()
    bp[a, b] += d
    bm[a, b] -= d
    num = (float(pq.energy_and_forces(c_box, bp, p, Q)["energy"]) - float(pq.energy_and_forces(c_box, bm, p, Q)["energy"])) / (2 * d)
    errs.append(abs(num - float(r["dE_dbox_cart"][a, b])))
out["pme_box_grad_cart_vs_fd_max"] = float(max(errs))
# 3) 大盒真空极限：稠密 Ewald（ε′ = 1）→ 开放边界 QEq
q_open = np.asarray(solve(m, coords, p, Q, tol=1e-13).z)
for L in (20.0, 30.0, 45.0):
    box = np.eye(3) * L
    pr = PeriodicQEq(m, coulomb="ewald_reference", alpha=6.0 / L * 1.2, cutoff=min(8.0, L / 2 - 0.1), n_images=2,
                     k_max=12, tol=1e-13, surface_eps=1.0)
    rq = pr.energy_and_forces(coords + L / 2, box, p, Q)
    out[f"vacuum_limit_L{L}"] = float(np.abs(np.asarray(rq["q"]) - q_open).max())
print(json.dumps(out, indent=1))
json.dump(out, open("probe_periodic_qeq.json", "w"), indent=1)
