"""S4 配体 97³ h=0.5、spl4/spl4、zero/zero、fp64、tol 1e-6：2.0 伴随 vs 3.0 包络，稳态 3 次中位数（181 CPU）。"""
import json, os, time
import jax, jax.numpy as jnp, numpy as np
from jaxpbsa.autodiff import make_energy_force
from jaxpbsa.functional import LinearSalt, PBModel
from jaxpbsa.openmm_io import load_canonical
from jaxpbsa.pb import PBParams
from jaxpbsa.pb.forces import make_force_solver
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig
d = load_canonical(root=os.getcwd()); lig = np.asarray(d["ligand_idx"])
c = jnp.asarray(np.asarray(d["positions_A"])[lig], jnp.float64); q = jnp.asarray(np.asarray(d["charge"])[lig], jnp.float64)
r = jnp.asarray(np.asarray(d["radii"])[lig], jnp.float64)
center = 0.5 * (np.asarray(c).min(0) + np.asarray(c).max(0))
G = GridSpec(tuple(float(center[i] - 24.0) for i in range(3)), (97, 97, 97), 0.5)
tol = 1e-6
env = make_energy_force(PBModel(eps_in=1.0, electrolyte=LinearSalt(0.15)), G, float(r.max()), SolveConfig(tol=tol, max_iter=20000))
p = PBParams(eps_in=1.0, eps_out=78.54, ionic_strength_M=0.15, ion_radius=2.0, gauss_selfcorr=False, tol=tol, max_iter=20000)
adj = make_force_solver(G, np.asarray(r), p, chgm="spl4", srfm="spl4", swin=0.3, boundary="zero", reference_boundary="zero")
out = {"n_atoms": int(len(q)), "grid": list(G.shape), "tol": tol}
for name, fn in (("adjoint_2_0", adj), ("envelope_3_0", env)):
    t0 = time.perf_counter(); o = fn(c, q, r); jax.block_until_ready(o["force_kcal_mol_A"]); first = time.perf_counter() - t0
    ts = []
    for _ in range(3):
        t0 = time.perf_counter(); o = fn(c, q, r); jax.block_until_ready(o["force_kcal_mol_A"]); ts.append(time.perf_counter() - t0)
    out[name] = {"first_s": first, "steady_median_s": float(np.median(ts)), "steady_s": ts,
                 "energy_kcal_mol": float(o["energy_kcal_mol"]),
                 "iters": [int(o.get("iters_solvent", -1)), int(o.get("iters_ref", -1))]}
    out[name + "_force"] = np.asarray(o["force_kcal_mol_A"]).tolist()
    print(name, {k: v for k, v in out[name].items()}, flush=True)
fa, fe = np.asarray(out["adjoint_2_0_force"]), np.asarray(out["envelope_3_0_force"])
out["force_maxabs_diff"] = float(np.abs(fa - fe).max()); out["force_max"] = float(np.abs(fa).max())
print("force maxabs diff", out["force_maxabs_diff"], "of max", out["force_max"], flush=True)
for k in ("adjoint_2_0_force", "envelope_3_0_force"): out.pop(k)
json.dump(out, open("experiments/2026-12-05_jaxpbsa3_m06/time_s4_ligand.json", "w"), indent=1)
