"""a6 复合物 HVP NaN 诊断：同一帧（rep01 代表帧）h = 0.8 Å，fp64 与 fp32，CPU；分别看 HVP 结果与各阶段是否有限。"""
import json
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/home/ruigengji/JAXPBSA/experiments/2026-12-06_paper_a6")
import a6_rf as A  # noqa: E402

info = json.load(open(A.HERE / "frames.json"))
fr = [f for f in info["frames"] if f["representative"] and f["replica"] == "rep01"][0]
q, rad, rec, lig = A.params()
pos = A.coords(fr["replica"], fr["frame"])
print("radii min/max", rad.min(), rad.max(), "n zero radius", int((rad == 0).sum()), "q abs max", np.abs(q).max())
d_lig, k = A.approach_direction(pos, lig, info)
for name, dt in (("f64", jnp.float64), ("f32", jnp.float32)):
    eng = A.engine_for(pos, rad, 0.8, dt, 1e-8 if dt == jnp.float64 else 1e-5)
    sysm = System = A.System.from_angstrom(jnp.asarray(pos, dt), jnp.asarray(q, dt), jnp.asarray(rad, dt))
    dC = np.zeros_like(pos); dC[lig] = d_lig
    t = jnp.asarray(dC / 10.0, dt)
    o = eng.energy_and_forces(sysm)
    hv = np.asarray(eng.hvp(sysm, t))
    rep = eng.hvp_report(sysm, t) if hasattr(eng, "hvp_report") else None
    bad = np.argwhere(~np.isfinite(hv))
    np.savez(A.HERE / f"diag_nan/hvp_{name}_{sys.argv[1]}.npz", hvp=hv, energy=float(o["energy"]), forces=np.asarray(o["forces"]))
    print(name, "E", float(o["energy"]), "status", [int(x) for x in o["status"]], "forces finite", bool(np.isfinite(np.asarray(o["forces"])).all()),
          "hvp nonfinite rows", len(bad), "first", bad[:5].tolist())
    if rep is not None:
        print(name, "hvp_report", {k_: (np.asarray(v).tolist() if np.ndim(v) else float(v) if np.isscalar(v) or np.ndim(v) == 0 else v) for k_, v in rep.items() if k_ != "hvp"})
