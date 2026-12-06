"""Thole 阻尼：由 φ 导出的 T 与显式 λ3/λ5 公式；轴向 Applequist 对；近距对稳定性；互易。181 CPU fp64。"""
import json

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from jaxpbsa.constants import COULOMB_K as K
from jaxpbsa.engine.result import STATUS_NAMES
from jaxpbsa.polarization import PolModel, PolParams, implicit_solve, solve, solve_dense

out = {}
a = 0.39
# 1) 稠密 Hessian 的偶极–偶极 3×3 块 = −k·T_Thole（显式 λ3/λ5）
rng = np.random.default_rng(0)
c = rng.uniform(-2, 2, (4, 3))
al = rng.uniform(0.5, 1.5, 4)
m = PolModel(False, True, "none", dipole_damping="thole", thole_a=a)
p = PolParams.create(4, alpha=al)
Kd = solve_dense(m, c, p, None)["K"]
errs = []
for i in range(4):
    for j in range(4):
        if i == j:
            continue
        d = c[i] - c[j]
        r = np.linalg.norm(d)
        x = a * r ** 3 / np.sqrt(al[i] * al[j])
        l3, l5 = 1 - np.exp(-x), 1 - (1 + x) * np.exp(-x)
        T = (3 * l5 * np.outer(d, d) / r ** 2 - l3 * np.eye(3)) / r ** 3
        errs.append(np.abs(Kd[3 * i:3 * i + 3, 3 * j:3 * j + 3] + K * T).max() / (K * np.abs(T).max()))
out["T_block_vs_explicit_max_rel"] = float(max(errs))
# 2) 轴向 Applequist 对（相同 α）：μ = αE/(1 − α T∥)，T∥ = (3λ5 − λ3)/r³
for rr in (1.1, 1.5, 2.0):
    al0, E = 1.0, 0.02
    p = PolParams.create(2, alpha=al0, e_ext=np.array([[E, 0, 0], [E, 0, 0]]))
    r_ = solve(m, np.array([[0, 0, 0], [rr, 0, 0]]), p, None, tol=1e-13)
    x = a * rr ** 3 / al0
    tpar = (3 * (1 - (1 + x) * np.exp(-x)) - (1 - np.exp(-x))) / rr ** 3
    ana = al0 * E / (1 - al0 * tpar)
    dn = solve_dense(m, np.array([[0, 0, 0], [rr, 0, 0]]), p, None)
    mp = PolModel(False, True, "none")
    dp = solve_dense(mp, np.array([[0, 0, 0], [rr, 0, 0]]), p, None)
    out[f"applequist_r{rr}"] = {"mu": float(r_.z[0]), "analytic": ana, "rel": abs(float(r_.z[0]) - ana) / ana,
                                "status": STATUS_NAMES[int(r_.status)], "thole_min_eig": dn["min_reduced_eig"],
                                "point_min_eig": dp["min_reduced_eig"]}
# 3) 互易（电荷 + 偶极，Thole）
from common import cluster  # noqa: E402
coords, groups, par = cluster(4, seed=4)
n = len(coords)
m = PolModel(True, True, "gaussian", groups, dipole_damping="thole")
p0 = PolParams.create(n, chi=par["chi"], eta=par["eta"], sigma=par["sigma"], alpha=par["alpha"])
cc = jnp.asarray(coords)
dq_de = np.asarray(jax.jacobian(lambda e: implicit_solve(m, cc, p0._replace(e_ext=e), jnp.zeros(4), tol=1e-13).z[:n])(p0.e_ext)).reshape(n, 3 * n)
dmu_dchi = np.asarray(jax.jacobian(lambda x: implicit_solve(m, cc, p0._replace(chi=x), jnp.zeros(4), tol=1e-13).z[n:])(p0.chi))
out["reciprocity_max_abs"] = float(np.abs(K * dmu_dchi + dq_de.T).max())
r_ = solve(m, coords, p0, jnp.zeros(4), tol=1e-12)
d = solve_dense(m, coords, p0, jnp.zeros(4))
out["cluster_cg_vs_dense"] = float(np.abs(np.asarray(r_.z) - d["z"]).max())
out["cluster_status"] = STATUS_NAMES[int(r_.status)]
print(json.dumps(out, indent=1))
json.dump(out, open("probe_thole.json", "w"), indent=1)
