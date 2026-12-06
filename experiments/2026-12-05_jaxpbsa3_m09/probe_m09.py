"""M09 Engine：单位换算、包络 vs 伴随（jax.grad(energy)）、padding、HVP 对 make_hvp（181 CPU fp64）。"""
import json
import jax, jax.numpy as jnp, numpy as np
from jaxpbsa.autodiff import make_energy_force, make_hvp
from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.pb.single_state import SolveConfig
cfg = SolveConfig(tol=1e-12, max_iter=20000, newton_max_iter=60, newton_inner_tol=1e-3)
grid = Grid((-0.8, -0.8, -0.8), (33, 33, 33), 0.05)
pos = np.array([[-0.2, 0.013, 0.007], [0.2, -0.011, 0.005]]); q = np.array([1.0, -0.6]); rad = np.array([0.18, 0.16])
sysm = System.create(pos, q, rad)
pad = System.create(np.vstack([pos, [[0.5, 0.5, 0.5]]]), np.append(q, 0.9), np.append(rad, 0.15), [True, True, False])
out = {}
for name, m in {"lin_sdh": pb_model(2.0, salt_molar=0.15, boundary="sdh"),
                "npb_zero": pb_model(2.0, ions=((1, 0.15), (-1, 0.15)), boundary="zero")}.items():
    eng = Engine(m, grid, 0.18, cfg)
    ef = eng.energy_and_forces(sysm)
    ref = make_energy_force(m, grid.spec(), 1.8, cfg, eng.reference_boundary)(jnp.asarray(pos * 10), jnp.asarray(q), jnp.asarray(rad * 10))
    e_adj, g_adj = jax.jit(jax.value_and_grad(lambda R: eng.energy(sysm.replace(positions=R))))(sysm.positions)
    t = np.random.default_rng(3).normal(size=pos.shape)
    hv = eng.hvp(sysm, t)
    efp = eng.energy_and_forces(pad)
    hv_ref = make_hvp(m, grid.spec(), 1.8, cfg, eng.reference_boundary)(jnp.asarray(pos * 10), jnp.asarray(q), jnp.asarray(rad * 10), jnp.asarray(t * 10), jnp.zeros(2), jnp.zeros(2))[0]
    row = {"E_kJ": float(ef["energy"]), "E_unit_rel": abs(float(ef["energy"]) - 4.184 * float(ref["energy_kcal_mol"])) / abs(float(ef["energy"])),
           "F_unit_maxabs": float(jnp.abs(ef["forces"] - 41.84 * ref["force_kcal_mol_A"]).max()),
           "E_energy_vs_env_rel": abs(float(e_adj) - float(ef["energy"])) / abs(float(ef["energy"])),
           "F_env_vs_adj_maxabs": float(jnp.abs(ef["forces"] + g_adj).max()), "F_max": float(jnp.abs(ef["forces"]).max()),
           "pad_E_diff": abs(float(efp["energy"]) - float(ef["energy"])), "pad_F_diff": float(jnp.abs(efp["forces"][:2] - ef["forces"]).max()), "pad_hvp_diff": float(jnp.abs(eng.hvp(pad, np.vstack([t, [[1.0, 2.0, 3.0]]]))[:2] - hv).max()),
           "pad_F_padded": float(jnp.abs(efp["forces"][2]).max()),
           "hvp_unit_maxabs": float(jnp.abs(hv - 41.84 * hv_ref).max()), "hvp_max": float(jnp.abs(hv).max()),
           "caps": eng.capabilities()}
    out[name] = row; print(name, json.dumps(row, ensure_ascii=False), flush=True)
json.dump(out, open("experiments/2026-12-05_jaxpbsa3_m09/probe_m09.json", "w"), indent=1, ensure_ascii=False)
