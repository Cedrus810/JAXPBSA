"""M05 补点：h=0.0625（193³）、w=0.15 与 0.3，三个解析算例的 U（181 CPU fp64，MG-PCG）。"""
import json, math, time, sys
import jax, jax.numpy as jnp, numpy as np
sys.path.insert(0, "experiments/2026-12-05_jaxpbsa3_m05")
from jaxpbsa.autodiff import make_energy
from jaxpbsa.functional import PBModel
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig
import probe_m05_cases as pc
OUT = "experiments/2026-12-05_jaxpbsa3_m05/probe_m05_fine.json"
rows = []
h = 0.0625; n = int(round(2 * pc.LH / h)) + 1
G = GridSpec((-pc.LH,) * 3, (n, n, n), h)
cfg = SolveConfig(tol=1e-9, max_iter=50000, use_mg=True)
for w in (0.15, 0.3):
    for name, cs in pc.CASES.items():
        c, q, r = (jnp.asarray(cs[x], jnp.float64) for x in ("c", "q", "r"))
        m = PBModel(eps_in=1.0, eps_out=pc.EO, swin=w, electrolyte=cs["el"], ion_radius=cs["irad"], boundary="sdh")
        t0 = time.perf_counter()
        u = float(make_energy(m, G, float(r.max()), cfg, "coulomb")(c, q, r))
        row = {"case": name, "h": h, "w": w, "analytic": cs["ref"], "U": u, "seconds": time.perf_counter() - t0}
        rows.append(row); print(json.dumps(row), flush=True); json.dump(rows, open(OUT, "w"), indent=1)
