"""第 7 项：温度、表面窗口 w、离子排除半径、NPB 离子浓度的包络梯度 vs 中心差分（每个 θ±δ 重建 Engine）。181 CPU fp64。"""
import json

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.pb.single_state import SolveConfig

CFG = SolveConfig(tol=1e-12, max_iter=20000, use_mg=True)
G = Grid((-0.8, -0.8, -0.8), (33, 33, 33), 0.05)
S = System.create(np.array([[-0.2, 0.013, 0.007], [0.2, -0.011, 0.005]]), [1.0, -0.6], [0.18, 0.16])


def E(**kw):
    ei = kw.pop("eps_in")
    return float(Engine(pb_model(ei, 78.54, **kw), G, 0.2, CFG).energy_and_forces(S)["energy"])


out = {}
for name, base in (("lin_sdh", dict(eps_in=2.0, salt_molar=0.15, boundary="sdh")),
                   ("lin_zero", dict(eps_in=2.0, salt_molar=0.15, boundary="zero")),
                   ("npb_sdh", dict(eps_in=2.0, ions=((1.0, 0.15), (-1.0, 0.15)), boundary="sdh")),
                   ("npb21_sdh", dict(eps_in=2.0, ions=((2.0, 0.1), (-1.0, 0.2)), boundary="sdh"))):
    kw = dict(base)
    ei = kw.pop("eps_in")
    pg = Engine(pb_model(ei, 78.54, **kw), G, 0.2, CFG).parameter_gradients(S)
    row = {"grad_valid": bool(pg["grad_valid"])}
    for p, key, b0, d in (("swin_nm", "dE_dswin_nm", 0.03, 1e-5), ("ion_radius_nm", "dE_dion_radius_nm", 0.2, 1e-5)):
        num = (E(**{**base, p: b0 + d}) - E(**{**base, p: b0 - d})) / (2 * d)
        an = float(pg[key])
        row[p] = {"analytic": an, "fd": num, "rel_err": abs(an - num) / abs(an)}
    if "salt_molar" in base:
        # T 只经 κ² ∝ I/(ε_out T) 进入：dE/dT = −(I/T)·dE/dI（dE/dI 已对差分验证）
        an_t = float(pg["dE_dtemperature"])
        ident = -(0.15 / 298.15) * float(pg["dE_dsalt_molar"])
        row["temperature"] = {"analytic": an_t, "identity_-I/T_dEdI": ident, "rel_err": abs(an_t - ident) / abs(an_t)}
    if "ions" in base:
        ions = base["ions"]
        c = np.array([x[1] for x in ions])
        d = 1e-5
        num = (E(**{**base, "ions": tuple((z, cc * (1 + d)) for (z, _), cc in zip(ions, c))})
               - E(**{**base, "ions": tuple((z, cc * (1 - d)) for (z, _), cc in zip(ions, c))})) / (2 * d)
        an = float(np.dot(np.asarray(pg["dE_dion_conc_molar"]), c))
        row["ion_conc_neutral_scaling"] = {"analytic": an, "fd": num, "rel_err": abs(an - num) / abs(an),
                                           "grad": np.asarray(pg["dE_dion_conc_molar"]).tolist()}
    out[name] = row
    print(name, json.dumps(row), flush=True)
    json.dump(out, open("probe_params2.json", "w"), indent=1)
