"""M05 解析对照：Born、Kirkwood（偏心电荷）、Debye–Hückel；U = ΔJ* − ΔW_out 与 ½ρᵀΔu；h、w 扫描（181 CPU fp64）。"""
import json, math, time
import jax, jax.numpy as jnp, numpy as np
from jaxpbsa.autodiff import make_energy_force
from jaxpbsa.constants import COULOMB_K, KT_TO_KCAL, debye_kappa2
from jaxpbsa.functional import LinearSalt, PBModel, lower
from jaxpbsa.pb.charges import interpolate_bspline
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig

OUT = "experiments/2026-12-05_jaxpbsa3_m05/probe_m05.json"
EO, A, LH = 78.54, 2.0, 6.0
def kirkwood(ei, eo, a, s, nmax=80):
    return 0.5 * COULOMB_K * sum((n + 1) * (ei - eo) / (ei * (n * ei + (n + 1) * eo)) * s ** (2 * n) / a ** (2 * n + 1) for n in range(nmax))
k = math.sqrt(debye_kappa2(0.15, EO))
cases = {
    "born": dict(c=[[0., 0., 0.]], q=[1.0], r=[A], el=None, irad=2.0, ref=kirkwood(1.0, EO, A, 0.0)),
    "kirkwood_s1": dict(c=[[1., 0., 0.], [0., 0., 0.], [-1., 0., 0.]], q=[1.0, 0.0, 0.0], r=[0.5, A, 0.5], el=None, irad=2.0,
                        ref=kirkwood(1.0, EO, A, 1.0)),
    "debye_huckel": dict(c=[[0., 0., 0.]], q=[1.0], r=[A], el=LinearSalt(0.15), irad=0.0,
                         ref=0.5 * COULOMB_K * (1 / (EO * A * (1 + k * A)) - 1 / A)),
}
rows = []
for name, cs in cases.items():
    c, q, r = (jnp.asarray(cs[x], jnp.float64) for x in ("c", "q", "r"))
    for h in (0.25, 0.125):
        n = int(round(2 * LH / h)) + 1
        G = GridSpec((-LH, -LH, -LH), (n, n, n), h)
        cfg = SolveConfig(tol=1e-10, max_iter=50000, use_mg=n >= 97)
        for w in (0.3, 0.15):
            m = PBModel(eps_in=1.0, eps_out=EO, swin=w, electrolyte=cs["el"], ion_radius=cs["irad"], boundary="sdh")
            t0 = time.perf_counter()
            o = make_energy_force(m, G, float(r.max()), cfg, "coulomb")(c, q, r)
            Ls, Lr = lower(m, G, float(r.max())), lower(m.reference("coulomb"), G, float(r.max()))
            us = Ls.solve(jax.jit(Ls.fields)(c, q, r), cfg).u; ur = Lr.solve(jax.jit(Lr.fields)(c, q, r), cfg).u
            half = float(0.5 * jnp.sum(q * (interpolate_bspline(us, c, G, 4) - interpolate_bspline(ur, c, G, 4)))) * KT_TO_KCAL
            row = {"case": name, "h": h, "w": w, "analytic": cs["ref"], "U": float(o["energy_kcal_mol"]),
                   "delta_J": float(o["delta_J_kcal_mol"]), "delta_W_out": float(o["delta_W_out_kcal_mol"]),
                   "half_rho_du": half, "U_minus_half": float(o["energy_kcal_mol"]) - half,
                   "grad_valid": bool(o["grad_valid"]), "seconds": time.perf_counter() - t0}
            rows.append(row); print(json.dumps(row), flush=True); json.dump(rows, open(OUT, "w"), indent=1)
