"""参考态 DST vs PCG+MG：解、能量、力的差（181 CPU fp64；偶极 33³ 与 S4 配体 97³）。"""
import json
import time

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.pb.single_state import SolveConfig

out = {}
cfg = SolveConfig(tol=1e-10, max_iter=20000, use_mg=True)
dip = (System.create(np.array([[-0.2, 0.013, 0.007], [0.2, -0.011, 0.005]]), [1.0, -0.6], [0.18, 0.16]),
       Grid((-0.8,) * 3, (33,) * 3, 0.05))
for name, (s, g) in {"dipole": dip}.items():
    for bnd in ("sdh", "zero"):
        eng = Engine(pb_model(2.0, 78.54, salt_molar=0.15, boundary=bnd), g, 0.18, cfg)
        c, q, r = eng._internal(s)
        f = eng._lr.fields(c, q, r)
        r_dst = eng._lr.solve(f, cfg)
        # 强制 PCG：临时把参考态当非均匀（复制 Lowered 并把 eps_out 改成 float 但不同值不行），直接调 solve_state
        from jaxpbsa.pb.single_state import solve_state
        lin = solve_state(f, eng._lr.grid, cfg)
        du = float(jnp.abs(r_dst.u - lin.u).max())
        o = eng.energy_and_forces(s)
        out[f"{name}_{bnd}"] = {"dst_status": int(r_dst.status), "dst_relres": float(r_dst.relative_residual),
                                "pcg_relres": float(lin.relres), "pcg_iters": int(lin.iters), "max_abs_du_kT_e": du,
                                "max_abs_u": float(jnp.abs(lin.u).max()), "energy_kJ_mol": float(o["energy"]),
                                "grad_valid": bool(o["grad_valid"])}
        print(name, bnd, json.dumps(out[f"{name}_{bnd}"]), flush=True)
json.dump(out, open("check_dst_ref.json", "w"), indent=1)
