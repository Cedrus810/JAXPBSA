"""R4：Engine.cv_function(quantity="pbsa") 对 12-12 pbsa_cv.pbsa_cv_fn("pbsa")（CLN025，fp64，97³ h 0.5 Å，tol 1e-8），3 帧。"""
import json, sys
from pathlib import Path
import numpy as np
EXP = Path("/home/ruigengji/JAXPBSA/experiments")
sys.path.insert(0, str(EXP / "2026-12-12_cln025_pbsa"))
import pbsa_cv as P  # noqa: E402  （设置 sys.path、x64）
import cln025 as C  # noqa: E402
import pbcv  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jaxpbsa.engine import Engine, Grid, System  # noqa: E402
from jaxpbsa.pb.single_state import SolveConfig  # noqa: E402
out = Path(sys.argv[1])
prm, crd, sysm, npep, q, rad, ca, cv = P.setup("fp64")
P._SA["cv"], P._SA["sa"] = cv, P.make_sa(rad, P.W_DEFAULT)[0]
eng = Engine(pbcv.MODEL, Grid((-2.4,) * 3, (97,) * 3, 0.05), float(rad.max()) / 10,
             SolveConfig(tol=1e-8, max_iter=20000, use_mg=True))
vg = eng.cv_function(System.create(np.zeros((npep, 3)), q, rad / 10), np.arange(npep), quantity="pbsa", sa_w_nm=P.W_DEFAULT / 10)
X = P.frames("native", n=3)
res = {"rows": []}
for k, x in enumerate(X):
    s_ref, g_ref, _ = P.pbsa_cv_fn("pbsa", x)
    s, g, ok = vg(jnp.asarray(x / 10))
    g = np.asarray(g) / 10                                              # kJ/mol/nm → kJ/mol/Å
    row = {"frame": k, "s_engine": float(s), "s_ref": float(s_ref), "abs_diff_kJ": abs(float(s) - float(s_ref)),
           "grad_rel": float(np.abs(g - np.asarray(g_ref)).max() / np.abs(np.asarray(g_ref)).max()), "valid": bool(ok)}
    print(row, flush=True)
    res["rows"].append(row)
    out.write_text(json.dumps(res, indent=1) + "\n")
