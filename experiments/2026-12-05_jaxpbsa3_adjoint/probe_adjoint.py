"""energy_grad_report 实测：伴随修正项 vs（隐式梯度 − 包络梯度），不同前向 tol 与模型。181 CPU fp64。"""
import json

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.engine.result import STATUS_NAMES
from jaxpbsa.pb.single_state import SolveConfig

G = Grid((-0.8, -0.8, -0.8), (33, 33, 33), 0.05)
S = System.create(np.array([[-0.2, 0.013, 0.007], [0.2, -0.011, 0.005]]), [1.0, -0.6], [0.18, 0.16])
out = {}
for mname, m in (("lin_sdh", pb_model(2.0, 78.54, salt_molar=0.15, boundary="sdh")),
                 ("npb_sdh", pb_model(2.0, 78.54, ions=((1.0, 0.15), (-1.0, 0.15)), boundary="sdh"))):
    for tol in (1e-4, 1e-6, 1e-10):
        eng = Engine(m, G, 0.18, SolveConfig(tol=tol, max_iter=20000, use_mg=True))
        g_imp = np.asarray(jax.grad(lambda p: eng.energy(S.replace(positions=p)))(S.positions))
        f_env = np.asarray(eng.energy_and_forces(S)["forces"])
        rep = eng.energy_grad_report(S)
        diff = g_imp + f_env
        corr = np.asarray(rep["adjoint_correction"])
        row = {"implicit_minus_envelope_max": float(np.abs(diff).max()), "adjoint_correction_max": float(np.abs(corr).max()),
               "match_max_abs": float(np.abs(diff - corr).max()), "max_abs_force": float(np.abs(f_env).max()),
               "adjoint_status": [STATUS_NAMES[int(rep[f"adjoint_status_{k}"])] for k in ("solvent", "ref")],
               "adjoint_relres": [float(rep[f"adjoint_relres_{k}"]) for k in ("solvent", "ref")],
               "adjoint_iters": [int(rep[f"adjoint_iterations_{k}"]) for k in ("solvent", "ref")]}
        out[f"{mname}_tol{tol:g}"] = row
        print(mname, tol, json.dumps(row), flush=True)
        json.dump(out, open("probe_adjoint.json", "w"), indent=1)
