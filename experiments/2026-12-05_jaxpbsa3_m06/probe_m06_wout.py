"""M06 包络力：与 2.0 伴随路径对照、有限差分 δ 扫描、残差律（181 CPU fp64，33³ h=0.5）。"""
import json, time
import jax, jax.numpy as jnp, numpy as np
from jaxpbsa.autodiff import make_energy, make_energy_force
from jaxpbsa.functional import Ions, LinearSalt, PBModel
from jaxpbsa.pb import PBParams
from jaxpbsa.pb.forces import make_force_solver
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig

OUT = "experiments/2026-12-05_jaxpbsa3_m06/probe_m06_wout.json"
G = GridSpec((-8.0, -8.0, -8.0), (33, 33, 33), 0.5)
DIP = (jnp.asarray([[-2.0, 0.13, 0.07], [2.0, -0.11, 0.05]]), jnp.asarray([1.0, -0.6]), jnp.asarray([1.8, 1.6]))
ION = (jnp.asarray([[0.13, 0.07, 0.21]]), jnp.asarray([1.0]), jnp.asarray([2.0]))
cfg = lambda tol: SolveConfig(tol=tol, max_iter=20000, newton_max_iter=60, newton_inner_tol=1e-3)
res = {}
def dump(): json.dump(res, open(OUT, "w"), indent=1)

# A: zero/zero 线性，对 2.0 伴随
lin0 = PBModel(eps_in=2.0, electrolyte=LinearSalt(0.15), boundary="zero")
p = PBParams(eps_in=2.0, eps_out=78.54, ionic_strength_M=0.15, ion_radius=2.0, gauss_selfcorr=False, tol=1e-12, max_iter=20000)
for name, (c, q, r) in (("ion", ION), ("dipole", DIP)):
    env = make_energy_force(lin0, G, float(r.max()), cfg(1e-12))(c, q, r)
    adj = make_force_solver(G, np.asarray(r), p, chgm="spl4", srfm="spl4", swin=0.3, boundary="zero", reference_boundary="zero")(c, q, r)
    fe, fa = np.asarray(env["force_kcal_mol_A"]), np.asarray(adj["force_kcal_mol_A"])
    res[f"A/{name}"] = {"E_env": float(env["energy_kcal_mol"]), "E_adj": float(adj["energy_kcal_mol"]),
                        "E_rel": float(abs(env["energy_kcal_mol"] - adj["energy_kcal_mol"]) / abs(adj["energy_kcal_mol"])),
                        "F_maxabs_diff": float(np.abs(fe - fa).max()), "F_max": float(np.abs(fa).max()),
                        "grad_valid": bool(env["grad_valid"])}
    print("A", name, res[f"A/{name}"], flush=True); dump()

# B: 有限差分 δ 扫描
cases = {"lin_sdh_coulomb": (PBModel(eps_in=2.0, electrolyte=LinearSalt(0.15), boundary="sdh"), "coulomb"),
         "npb_zero": (PBModel(eps_in=2.0, electrolyte=Ions((1.0, -1.0), (0.15, 0.15)), boundary="zero"), "zero")}
for name, (m, rb) in cases.items():
    c, q, r = DIP
    out = make_energy_force(m, G, 1.8, cfg(1e-13), rb)(c, q, r)
    E = make_energy(m, G, 1.8, cfg(1e-13), rb)
    comps = {"R0x": ("c", (0, 0)), "R1y": ("c", (1, 1)), "q0": ("q", (0,)), "a1": ("r", (1,))}
    grads = {"c": -np.asarray(out["force_kcal_mol_A"]), "q": np.asarray(out["dE_dq"]), "r": np.asarray(out["dE_dradii"])}
    row = {}
    for cname, (which, idx) in comps.items():
        g = float(grads[which][idx]); errs = {}
        for d in (1e-2, 1e-3, 1e-4, 1e-5):
            def shifted(s):
                cc, qq, rr = c, q, r
                if which == "c": cc = c.at[idx].add(s)
                if which == "q": qq = q.at[idx].add(s)
                if which == "r": rr = r.at[idx].add(s)
                return float(E(cc, qq, rr))
            fd = (shifted(d) - shifted(-d)) / (2 * d)
            errs[str(d)] = abs(fd - g)
        row[cname] = {"grad": g, "abs_err": errs}
    res[f"B/{name}"] = row
    print("B", name, json.dumps(row), flush=True); dump()

# C: 残差律（dipole，lin0），参考 tol 1e-12
c, q, r = DIP
ref = np.asarray(make_energy_force(lin0, G, 1.8, cfg(1e-12))(c, q, r)["force_kcal_mol_A"])
pref = np.asarray(make_force_solver(G, np.asarray(r), p, chgm="spl4", srfm="spl4", swin=0.3, boundary="zero", reference_boundary="zero")(c, q, r)["force_kcal_mol_A"])
rows = {}
for tol in (1e-4, 1e-6, 1e-8):
    fe = np.asarray(make_energy_force(lin0, G, 1.8, cfg(tol))(c, q, r)["force_kcal_mol_A"])
    pt = PBParams(eps_in=2.0, eps_out=78.54, ionic_strength_M=0.15, ion_radius=2.0, gauss_selfcorr=False, tol=tol, max_iter=20000)
    fa = np.asarray(make_force_solver(G, np.asarray(r), pt, chgm="spl4", srfm="spl4", swin=0.3, boundary="zero", reference_boundary="zero")(c, q, r)["force_kcal_mol_A"])
    rows[str(tol)] = {"env_err": float(np.abs(fe - ref).max()), "adj_err": float(np.abs(fa - pref).max())}
res["C/dipole"] = rows; res["C/F_max"] = float(np.abs(ref).max())
print("C", json.dumps(rows), flush=True); dump()
