"""ΔJ*（包络）与 ½ρᵀΔu（物理，经 implicit_solve 伴随）的力差：偏心离子与中性偶极（溶剂 dh_netcharge / sdh，参考 coulomb）。"""
import json
import jax, jax.numpy as jnp, numpy as np
from jaxpbsa.autodiff import implicit_solve, make_energy_force
from jaxpbsa.constants import KT_TO_KCAL
from jaxpbsa.functional import LinearSalt, PBModel, lower
from jaxpbsa.pb.charges import interpolate_bspline
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig
G = GridSpec((-8.0, -8.0, -8.0), (65, 65, 65), 0.25)
cfg = SolveConfig(tol=1e-10, max_iter=50000)
out = {}
systems = {"ion_offcenter": (jnp.asarray([[1.0, 0.3, -0.4]]), jnp.asarray([1.0]), jnp.asarray([2.0])),
           "dipole_neutral": (jnp.asarray([[-2.0, 0.13, 0.07], [2.0, -0.11, 0.05]]), jnp.asarray([1.0, -1.0]), jnp.asarray([1.8, 1.6]))}
for bc in ("dh_netcharge", "sdh"):
    for name, (c, q, r) in systems.items():
        m = PBModel(eps_in=1.0, electrolyte=None, boundary=bc)
        Ls, Lr = lower(m, G, float(r.max())), lower(m.reference("coulomb"), G, float(r.max()))
        def half(cc):
            fs, fr = Ls.fields(cc, q, r), Lr.fields(cc, q, r)
            us, ur = implicit_solve(Ls, fs, cfg).u, implicit_solve(Lr, fr, cfg).u
            return 0.5 * jnp.sum(q * (interpolate_bspline(us, cc, G, 4) - interpolate_bspline(ur, cc, G, 4))) * KT_TO_KCAL
        e_half, g_half = jax.jit(jax.value_and_grad(half))(c)
        env = make_energy_force(m, G, float(r.max()), cfg, "coulomb")(c, q, r)
        f_half, f_env = -np.asarray(g_half), np.asarray(env["force_kcal_mol_A"])
        row = {"E_half": float(e_half), "E_deltaJ": float(env["energy_kcal_mol"]),
               "F_half": f_half.tolist(), "F_env": f_env.tolist(),
               "F_maxabs_diff": float(np.abs(f_half - f_env).max()), "F_half_max": float(np.abs(f_half).max())}
        out[f"{bc}/{name}"] = row; print(bc, name, json.dumps(row), flush=True)
json.dump(out, open("experiments/2026-12-05_jaxpbsa3_m05/probe_force_definition.json", "w"), indent=1)
