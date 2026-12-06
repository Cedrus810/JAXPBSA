"""M03 测试容差依据（181 CPU fp64，33³ h=0.5）。"""
import json
import jax, jax.numpy as jnp, numpy as np
from jaxpbsa.constants import BJERRUM_VAC
from jaxpbsa.functional import Ions, LinearSalt, PBModel, lower, metric_constant
from jaxpbsa.pb import PBParams
from jaxpbsa.pb.forces import make_force_solver
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.nonlinear_ions import npbe_energy_kT
from jaxpbsa.pb.observables import state_energy_volume_kT
from jaxpbsa.pb.single_state import SolveConfig

G = GridSpec((-8.0, -8.0, -8.0), (33, 33, 33), 0.5)
C = jnp.asarray([[-2.0, 0.13, 0.07], [2.0, -0.11, 0.05]]); Q = jnp.asarray([1.0, -1.0]); R = jnp.asarray([1.8, 1.8])
CI = jnp.asarray([[0.13, 0.07, 0.21]]); QI = jnp.asarray([1.0]); RI = jnp.asarray([2.0])
CFG = SolveConfig(tol=1e-12, max_iter=20000, newton_max_iter=60, newton_inner_tol=1e-3)
out = {}
combos = {"lin_zero": PBModel(eps_in=2.0, electrolyte=LinearSalt(0.15), boundary="zero"),
          "lin_sdh": PBModel(eps_in=2.0, electrolyte=LinearSalt(0.15), boundary="sdh"),
          "npb_zero": PBModel(eps_in=2.0, electrolyte=Ions((1.0, -1.0), (0.15, 0.15)), boundary="zero"),
          "npb_sdh": PBModel(eps_in=2.0, electrolyte=Ions((1.0, -1.0), (0.15, 0.15)), boundary="sdh")}
for name, m in combos.items():
    for sysname, (c, q, r) in {"ion": (CI, QI, RI), "dipole": (C, Q, R)}.items():
        L = lower(m, G, float(r.max())); f = L.fields(c, q, r)
        v = jnp.asarray(np.random.default_rng(0).normal(size=G.shape)) * 3.0
        g = jax.grad(L.energy)(v, f); ref = -metric_constant(G.h) * L.residual(v, f)
        out[f"{name}/{sysname}/grad_rel"] = float(jnp.max(jnp.abs(g - ref)) / jnp.max(jnp.abs(ref)))
        res = L.solve(f, CFG)
        out[f"{name}/{sysname}/status"] = int(res.status)
        if name == "lin_zero":
            rho = f.b * metric_constant(1.0)
            e2 = state_energy_volume_kT(res.u, rho, G); J = L.energy(res.u, f)
            out[f"{name}/{sysname}/J_vs_volume_rel"] = float(abs(J - e2) / abs(e2))
        if name == "npb_zero":
            J = L.energy(res.u, f)
            qf = metric_constant(G.h) * jnp.sum(f.b * res.u)
            ap = npbe_energy_kT(res.u, qf, f.eps_x, f.eps_y, f.eps_z, f.kbar2, G, 4 * np.pi * BJERRUM_VAC,
                                L.ion_q, L.ion_s, zkappa2=m.eps_out * m.kappa2_phys())
            out[f"{name}/{sysname}/J_vs_apbs_rel"] = float(abs(J - ap["total"]) / abs(ap["total"]))
        if name in ("lin_zero", "lin_sdh"):
            p = PBParams(eps_in=2.0, eps_out=78.54, ionic_strength_M=0.15, ion_radius=2.0,
                         gauss_selfcorr=False, tol=1e-12, max_iter=20000)
            fs = make_force_solver(G, np.asarray(r), p, chgm="spl4", srfm="spl4", swin=0.3,
                                   boundary=m.boundary, reference_boundary="zero", return_fields=True)
            o = fs(c, q, r)
            for k in ("eps_x", "eps_y", "eps_z", "kbar2"):
                out[f"{name}/{sysname}/{k}_maxabs"] = float(jnp.max(jnp.abs(o[k] - getattr(f, k))))
            out[f"{name}/{sysname}/u_vs_2.0_rel"] = float(jnp.max(jnp.abs(o["u_solvent"] - res.u)) / jnp.max(jnp.abs(res.u)))
# 弱场极限
lin = lower(combos["lin_zero"], G, 1.8); npb = lower(combos["npb_zero"], G, 1.8)
ts, rat = [0.4, 0.2, 0.1, 0.05], []
for t in ts:
    fl = lin.fields(C, Q * t, R); fn = npb.fields(C, Q * t, R)
    jl = lin.energy(lin.solve(fl, CFG).u, fl); jn = npb.energy(npb.solve(fn, CFG).u, fn)
    rat.append(float(jn / jl - 1.0))
out["weak_field_t"] = ts; out["weak_field_ratio_minus_1"] = rat
out["weak_field_slopes"] = [float(np.log(abs(rat[i] / rat[i + 1])) / np.log(2)) for i in range(len(ts) - 1)]
print(json.dumps(out, indent=1))
json.dump(out, open("experiments/2026-12-04_jaxpbsa3_m03/probe_m03_tol.json", "w"), indent=1)
