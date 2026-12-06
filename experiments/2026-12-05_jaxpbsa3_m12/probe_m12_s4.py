"""M12 S4 配体（180 原子，97³ h=0.5，fp64，tol 1e-8）：稠密 K、谱衰减、最优截断与随机低秩误差（181 CPU）。"""
import json, os, time
import jax, jax.numpy as jnp, numpy as np
from jaxpbsa.autodiff import make_energy
from jaxpbsa.functional import LinearSalt, PBModel
from jaxpbsa.openmm_io import load_canonical
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig
from jaxpbsa.response import ResponseOperator, adaptive_lowrank, randomized_lowrank
OUT = "experiments/2026-12-05_jaxpbsa3_m12/probe_m12_s4.json"
d = load_canonical(root=os.getcwd()); lig = np.asarray(d["ligand_idx"])
c = np.asarray(d["positions_A"])[lig]; q = np.asarray(d["charge"])[lig]; r = np.asarray(d["radii"])[lig]
center = 0.5 * (c.min(0) + c.max(0))
G = GridSpec(tuple(float(center[i] - 24.0) for i in range(3)), (97, 97, 97), 0.5)
cfg = SolveConfig(tol=1e-8, max_iter=20000)
m = PBModel(eps_in=1.0, electrolyte=LinearSalt(0.15), boundary="sdh")
op = ResponseOperator(m, G, float(r.max()), c, r, cfg)
out = {"n": op.n}
t0 = time.perf_counter(); K, ok = op.dense(block=20); out["dense_s"] = time.perf_counter() - t0
K = np.asarray(K); np.save("experiments/2026-12-05_jaxpbsa3_m12/K_s4_ligand.npy", K)
out["dense_all_valid"] = bool(jnp.all(ok)); out["sym_rel"] = float(np.linalg.norm(K - K.T) / np.linalg.norm(K))
Ks = 0.5 * (K + K.T); w, V = np.linalg.eigh(Ks); out["eigs"] = w.tolist()
Uq = float(0.5 * q @ Ks @ q)
U = float(make_energy(m, G, float(r.max()), cfg, "coulomb")(jnp.asarray(c), jnp.asarray(q), jnp.asarray(r)))
out["U_direct"] = U; out["U_quadratic"] = Uq; out["U_rel"] = abs(U - Uq) / abs(U)
order = np.argsort(-np.abs(w)); rows = []
for k in (5, 10, 20, 40, 80, 120):
    idx = order[:k]; Ak = (V[:, idx] * w[idx]) @ V[:, idx].T
    best = float(np.linalg.norm(Ks - Ak, 2) / np.linalg.norm(Ks, 2)); best_e = abs(0.5 * q @ Ak @ q - Uq) / abs(Uq)
    lr = randomized_lowrank(op, k, oversample=10, key=jax.random.PRNGKey(k), n_power=1)
    A = np.asarray(lr.Q @ lr.B @ lr.Q.T)
    rows.append({"rank": k, "optimal_rel_2norm": best, "optimal_energy_rel": best_e,
                 "rand_rel_2norm": float(np.linalg.norm(Ks - A, 2) / np.linalg.norm(Ks, 2)),
                 "rand_probe_estimate": lr.error_estimate, "rand_energy_rel": abs(float(lr.energy(jnp.asarray(q))) - Uq) / abs(Uq),
                 "n_applies": lr.n_applies})
    print(json.dumps(rows[-1]), flush=True); out["lowrank"] = rows; json.dump(out, open(OUT, "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("eigs", "lowrank")}), flush=True)
json.dump(out, open(OUT, "w"), indent=1)
