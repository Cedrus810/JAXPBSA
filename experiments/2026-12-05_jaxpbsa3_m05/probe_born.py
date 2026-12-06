"""M05 Born 离子：ΔJ* 与 ½ρᵀΔu 两种能量对解析 Born 能；网格 h、表面窗口 w 扫描（181 CPU fp64）。
溶剂态边界 dh_netcharge（κ=0、电荷在网格中心时 = q l_B/(ε_out r)，对尖锐界面精确），参考态 coulomb（ε_in，精确）。"""
import json, time
import jax, jax.numpy as jnp, numpy as np
from jaxpbsa.constants import COULOMB_K, KT_TO_KCAL
from jaxpbsa.functional import PBModel, lower, metric_constant
from jaxpbsa.pb.charges import interpolate_bspline
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig

OUT = "experiments/2026-12-05_jaxpbsa3_m05/probe_born.json"
A, Lhalf, EPS_OUT = 2.0, 6.0, 78.54
c, q, r = jnp.asarray([[0.0, 0.0, 0.0]]), jnp.asarray([1.0]), jnp.asarray([A])
rows = []
for eps_in in (1.0, 2.0):
    born = -0.5 * COULOMB_K * (1 / eps_in - 1 / EPS_OUT) / A
    for h in (0.5, 0.25, 0.125):
        n = int(round(2 * Lhalf / h)) + 1
        G = GridSpec((-Lhalf, -Lhalf, -Lhalf), (n, n, n), h)
        cfg = SolveConfig(tol=1e-10, max_iter=50000, use_mg=n >= 97)
        for w in (0.6, 0.3, 0.15):
            m = PBModel(eps_in=eps_in, eps_out=EPS_OUT, swin=w, boundary="dh_netcharge")
            Ls, Lr = lower(m, G, A), lower(m.reference("coulomb"), G, A)
            t0 = time.perf_counter()
            fs, fr = jax.jit(Ls.fields)(c, q, r), jax.jit(Lr.fields)(c, q, r)
            ss, sr = Ls.solve(fs, cfg), Lr.solve(fr, cfg)
            half = float(0.5 * jnp.sum(q * (interpolate_bspline(ss.u, c, G, 4) - interpolate_bspline(sr.u, c, G, 4)))) * KT_TO_KCAL
            dj = float(Ls.energy(ss.u, fs) - Lr.energy(sr.u, fr)) * KT_TO_KCAL
            row = {"eps_in": eps_in, "h": h, "w": w, "n": n, "born": born, "half_rho_du": half, "delta_J": dj,
                   "half_minus_born": half - born, "J_minus_born": dj - born,
                   "status": [int(ss.status), int(sr.status)], "seconds": time.perf_counter() - t0}
            rows.append(row); print(json.dumps(row), flush=True)
            json.dump(rows, open(OUT, "w"), indent=1)
