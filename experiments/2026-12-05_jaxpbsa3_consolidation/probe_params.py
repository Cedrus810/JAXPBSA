"""模型参数梯度（ε_in、ε_out、盐离子强度）vs 中心差分（每个 θ±δ 重新建 Engine）。181 CPU fp64。输出 probe_params.json。"""
import json
import time

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.pb.single_state import SolveConfig

CFG = SolveConfig(tol=1e-12, max_iter=20000)
G = Grid((-0.8, -0.8, -0.8), (33, 33, 33), 0.05)
S = System.create(np.array([[-0.2, 0.013, 0.007], [0.2, -0.011, 0.005]]), [1.0, -0.6], [0.18, 0.16])
ION = System.create(np.array([[0.01, 0.02, 0.0]]), [1.0], [0.2])
CASES = {
    "lin_sdh": dict(eps_in=2.0, salt_molar=0.15, boundary="sdh"),
    "lin_mdh": dict(eps_in=2.0, salt_molar=0.15, boundary="mdh"),
    "lin_dh_netcharge": dict(eps_in=2.0, salt_molar=0.15, boundary="dh_netcharge"),
    "lin_zero": dict(eps_in=2.0, salt_molar=0.15, boundary="zero"),
    "nosalt_sdh": dict(eps_in=1.0, boundary="sdh"),
    "npb_sdh": dict(eps_in=2.0, ions=((1.0, 0.15), (-1.0, 0.15)), boundary="sdh"),
}


def energy(kw, sysm):
    eo = kw.get("eps_out", 78.54)
    m = pb_model(kw["eps_in"], eo, **{k: v for k, v in kw.items() if k not in ("eps_in", "eps_out")})
    return float(Engine(m, G, 0.2, CFG).energy_and_forces(sysm)["energy"])


out = {}
for name, kw in CASES.items():
    t0 = time.perf_counter()
    m = pb_model(kw["eps_in"], 78.54, **{k: v for k, v in kw.items() if k != "eps_in"})
    sysm = ION if name == "lin_dh_netcharge" else S
    pg = Engine(m, G, 0.2, CFG).parameter_gradients(sysm)
    row = {"energy": float(pg["energy"]), "grad_valid": bool(pg["grad_valid"])}
    params = [("eps_in", "dE_deps_in", 1e-4), ("eps_out", "dE_deps_out", 1e-3)]
    if "salt_molar" in kw:
        params.append(("salt_molar", "dE_dsalt_molar", 1e-5))
    for p, key, d in params:
        base = kw.get(p, 78.54 if p == "eps_out" else None)
        ep = energy({**kw, p: base + d}, sysm)
        em = energy({**kw, p: base - d}, sysm)
        num = (ep - em) / (2 * d)
        an = float(pg[key])
        row[p] = {"analytic": an, "fd": num, "abs_err": abs(an - num), "rel_err": abs(an - num) / max(abs(an), 1e-30), "delta": d}
    row["_wall_s"] = time.perf_counter() - t0
    out[name] = row
    print(name, json.dumps(row), flush=True)
    json.dump(out, open("probe_params.json", "w"), indent=1)
