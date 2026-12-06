"""M12 小体系：二次型一致、对称、稠密 K、低秩误差 vs 探针估计（181 CPU fp64，33³ h=0.5，12 原子团簇）。"""
import json, time
import jax, jax.numpy as jnp, numpy as np
from jaxpbsa.autodiff import make_energy
from jaxpbsa.functional import LinearSalt, PBModel
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig
from jaxpbsa.response import ResponseOperator, adaptive_lowrank, randomized_lowrank

def cluster(n=12, seed=0):
    rng = np.random.default_rng(seed); pts = []
    while len(pts) < n:
        p = rng.uniform(-3.5, 3.5, 3)
        if np.linalg.norm(p) < 3.8 and all(np.linalg.norm(p - x) > 1.6 for x in pts): pts.append(p)
    return np.array(pts), rng.uniform(1.2, 1.8, n), rng.normal(0, 0.5, n)

G = GridSpec((-8., -8., -8.), (33, 33, 33), 0.5)
cfg = SolveConfig(tol=1e-11, max_iter=20000)
c, r, q = cluster()
m = PBModel(eps_in=2.0, electrolyte=LinearSalt(0.15), boundary="sdh")
op = ResponseOperator(m, G, float(r.max()), c, r, cfg)
out = {"n": op.n}
t0 = time.perf_counter(); K, ok = op.dense(block=12); out["dense_s"] = time.perf_counter() - t0
K = np.asarray(K); out["dense_all_valid"] = bool(jnp.all(ok))
out["sym_rel"] = float(np.linalg.norm(K - K.T) / np.linalg.norm(K))
U = float(make_energy(m, G, float(r.max()), cfg, "coulomb")(jnp.asarray(c), jnp.asarray(q), jnp.asarray(r)))
out["U_direct"] = U; out["U_quadratic"] = float(0.5 * q @ K @ q); out["U_rel"] = abs(out["U_quadratic"] - U) / abs(U)
rng = np.random.default_rng(5); u1, v1 = rng.normal(size=op.n), rng.normal(size=op.n)
out["bilinear_rel"] = float(abs(op.bilinear(u1, v1)[0] - op.bilinear(v1, u1)[0]) / abs(op.bilinear(u1, v1)[0]))
Ks = 0.5 * (K + K.T); w = np.linalg.eigvalsh(Ks); out["eigs"] = w.tolist()
rows = []
for k in (2, 4, 6, 8, 10, 12):
    lr = randomized_lowrank(op, k, oversample=4, key=jax.random.PRNGKey(k))
    A = np.asarray(lr.Q @ lr.B @ lr.Q.T)
    true = float(np.linalg.norm(Ks - A, 2) / np.linalg.norm(Ks, 2))
    eu = abs(float(lr.energy(jnp.asarray(q))) - out["U_quadratic"]) / abs(out["U_quadratic"])
    rows.append({"rank": k, "true_rel_2norm": true, "probe_estimate": lr.error_estimate, "energy_rel": eu, "n_applies": lr.n_applies})
out["lowrank"] = rows
ad = adaptive_lowrank(op, tol=1e-3, block=2, key=jax.random.PRNGKey(99))
out["adaptive_tol1e-3"] = {"rank": int(ad.Q.shape[1]), "estimate": ad.error_estimate, "n_applies": ad.n_applies,
                          "true_rel_2norm": float(np.linalg.norm(Ks - np.asarray(ad.Q @ ad.B @ ad.Q.T), 2) / np.linalg.norm(Ks, 2))}
print(json.dumps(out, indent=1))
json.dump(out, open("experiments/2026-12-05_jaxpbsa3_m12/probe_m12_small.json", "w"), indent=1)
